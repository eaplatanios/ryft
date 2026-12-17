//! Profiles one resident Inkling 2 decoder step on a single XLA device.
//!
//! The experiment builds the prefix by advancing the same executable one token at a time. Each timed invocation
//! starts with the same resident parameters, token IDs, activity mask and cache. The host waits for all results
//! before dispatching another invocation. The report separates submission and waiting, and retains paired timings.
//! Transfers, compilation, prefix construction, warmup and comparison to a full sequence run outside that interval.
//! A separate greedy validation mode feeds selected tokens back on device and checks against a serial decoder.
//!
//! With `--quantized`, the expert weights stay in the release formats across calls. The cached decoder and the
//! full-sequence reference both use [`QuantizedExpertProjector`] to quantize the activations.

use std::collections::HashSet;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use ryft_checkpoints::{CheckpointError, Importer, ParameterHandler, SafetensorsCheckpoint, XlaArrayHandler};
use ryft_core::{
    ArgMax, Array as HostArray, ArrayAddressing, ArrayType, ConvertElementType, DataType, DotInputPrecision, Execution,
    MeshAxis, MeshAxisType, Neg, ParameterPath, Parameterized, ProgramError, Reduce, Select, Slice, Softmax, Typed,
    bf16,
};
use ryft_experiments::inkling2::Inkling2Batch;
#[cfg(feature = "cutile")]
use ryft_experiments::inkling2_decode::DirectExpertProjector;
use ryft_models::inkling2::{
    INKLING_2_MINI_CHECKPOINT_FILE, Inkling2Cache, Inkling2Configuration, Inkling2Decoder, Inkling2Importer,
    Inkling2Inputs, inkling_2_mini_manifest,
};
use ryft_models::{
    ExpertProjector, FloatingExpertProjector, HuggingFaceTokenizer, QuantizedExpertProjector, SpecialTokenHandling,
    Tokenizer,
};
use ryft_xla::{
    Array, ArrayCompilationTracer, CompilationOptions, CompiledFunction, ExecutableFunction, Platform, Session,
    SessionCompilationOptions,
};
use serde_json::{Value, json};

/// Usage text of this binary.
const USAGE: &str = "\
usage: inkling2_decode [options]
  --platform <auto|cpu|cuda>   XLA platform (default: auto)
  --mini <directory>           pinned Mini release with config.json and its safetensors file
  --configuration <file>       custom config.json (default: reduced configuration)
  --checkpoint <file>          custom safetensors file (default: reproducible random weights)
  --quantized                  keep packed expert weights and scales from --mini or --checkpoint
  --nvfp4-layers <count>       leading NVFP4 layers for a custom quantized checkpoint (remaining layers use MXFP8)
  --compute-type <bf16|f32>    decoder computation and expert output type (default: bf16)
  --f32-dot-precision <mode>   default, high or highest (highest for f32 or --append-kernel, default otherwise)
  --batch-size <count>         independent rows (default: 1)
  --capacity <count>           cache slots per row (default: 16)
  --prefix-lengths <counts>    one length or a comma-separated length per row (default: 3)
  --shared-prefix <count>      leading tokens common to every row (default: 0)
  --seed <number>              seed for inputs and random weights (default: 0)
  --samples <count>            paired measurements after warmup (default: 16)
  --greedy-steps <count>       validate this many greedy predictions per row instead of timing a step
  --prompt <text>              literal Mini prompt per row for greedy validation (repeat for a batch)
  --refresh-output             repeat greedy validation after negating the output projection on device
  --append-kernel              use the cuTile cache update (requires cutile and CUDA)
  --compare-projections        compare expert and vocabulary projections (requires cutile and CUDA)
  --compare-gate-up            require bitwise agreement on one row with direct gate and up (requires cutile and CUDA)
  --compare-down               compare both direct variants bit for bit on one row (requires cutile and CUDA)
  --reverse                    reverse the projection comparison order
  --skip-reference             omit the full-sequence comparison on memory-limited Mini runs
  --memory-budget-mib <count>  budget for parameters and live cache storage in MiB (default: 65536)
  --estimate-only              report storage without opening weights or initializing XLA";

/// Parameters and state of one token step.
type StepInputs<P> = (Inkling2Decoder<P>, P, P, Inkling2Cache<P>);

/// Logits and all updated state of one token step.
type StepOutputs<P> = (P, Inkling2Cache<P>);

/// The executable accepts all weights and state at runtime.
type Step = ExecutableFunction<StepInputs<ArrayType>, StepOutputs<ArrayType>>;

/// Three arrays for choosing the next input on the device.
type Selection<P> = (P, P, P);

/// Keep the decoder executable identical to the serial control when testing ordinary feedback.
struct GreedyStep {
    /// Decodes the current tokens and advances the cache.
    decoder: Step,

    /// Maps logits, prompt tokens and a prompt mask to predictions, log probabilities and next inputs.
    select: ExecutableFunction<Selection<ArrayType>, Selection<ArrayType>>,
}

/// A single static choice for the compiled step. The vocabulary control keeps ordinary routing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Variant {
    Ordinary,
    Append,
    DirectShared,
    DirectGrouped,
    PreparedVocabulary,
}

impl Variant {
    /// Returns the label used in the measurement order and the per-variant report.
    fn name(self) -> &'static str {
        match self {
            Self::Ordinary => "ordinary",
            Self::Append => "append",
            Self::DirectShared => "direct_shared",
            Self::DirectGrouped => "direct_grouped",
            Self::PreparedVocabulary => "prepared_vocabulary",
        }
    }
}

/// The full comparison measures independent candidates. The two expert comparisons require bitwise agreement
/// with the ordinary step on every logit. The shared projection alone controls for its contribution to the
/// timing of the grouped down variant.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProjectionComparison {
    All,
    GateUp,
    Down,
}

impl ProjectionComparison {
    /// The full comparison still measures the vocabulary projection when direct expert kernels cannot run.
    fn variants(self, direct: bool, reverse: bool) -> Result<Vec<Variant>, Box<dyn Error>> {
        let mut variants = match self {
            Self::All if direct => {
                vec![Variant::Ordinary, Variant::DirectShared, Variant::DirectGrouped, Variant::PreparedVocabulary]
            }
            Self::All => vec![Variant::Ordinary, Variant::PreparedVocabulary],
            Self::GateUp if direct => vec![Variant::Ordinary, Variant::DirectShared],
            Self::GateUp => return Err("option `--compare-gate-up` requires a supported single-row decoder".into()),
            Self::Down if direct => vec![Variant::Ordinary, Variant::DirectShared, Variant::DirectGrouped],
            Self::Down => return Err("option `--compare-down` requires a supported single-row decoder".into()),
        };
        if reverse {
            variants.reverse();
        }
        Ok(variants)
    }
}

/// Observations of one projection run. Host snapshots allow the ordinary control to run last without
/// keeping any preceding executable or its device cache alive.
struct Observation {
    /// The static choice made before compilation.
    variant: Variant,

    /// Per-invocation measurements and checks independent of the ordinary control.
    report: Value,

    /// Downloaded logits of the last measured invocation.
    logits: Vec<f32>,

    /// Independently populated prefix, before the timed invocations.
    prefix: Inkling2Cache<HostArray>,

    /// Cache after the last measured invocation.
    next: Inkling2Cache<HostArray>,
}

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
    fn new(
        configuration: &Inkling2Configuration,
        batch: usize,
        capacity: usize,
        quantized: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let mut bf16_projections = HashSet::new();
        let mut weight_bytes = 0usize;
        let mut master_bytes = 0usize;
        let specifications = if quantized {
            Inkling2Decoder::quantized_specification(configuration)?
        } else {
            Inkling2Decoder::specification(configuration)
        };
        for (path, specification) in specifications.named_parameters() {
            let name = specification.name();
            let elements = specification.r#type().element_count()?.ok_or("expected static weights")?;
            let width = if !quantized
                && configuration.compute_type() == DataType::BF16
                && (name.ends_with(".mlp.experts.w13_weight") || name.ends_with(".mlp.experts.w2_weight"))
            {
                bf16_projections.insert(path);
                size_of::<bf16>()
            } else {
                ArrayAddressing::element_byte_width_for_data_type(specification.r#type().data_type())
            };
            weight_bytes = weight_bytes
                .checked_add(elements.checked_mul(width).ok_or("weight size overflow")?)
                .ok_or("weight size overflow")?;
            if !quantized {
                master_bytes = master_bytes
                    .checked_add(elements.checked_mul(size_of::<f32>()).ok_or("weight size overflow")?)
                    .ok_or("weight size overflow")?;
            }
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

    /// Includes the ordinary comparison cache when testing the kernel. Random initialization materializes every master
    /// on the host before upload, whereas the importer streams parameters from the checkpoint.
    fn budget_bytes(&self, append_kernel: bool, random: bool) -> u128 {
        let caches = if append_kernel { 3 } else { 2 };
        let host = if random { self.master_bytes } else { 0 };
        self.weight_bytes as u128 + caches * self.cache_bytes as u128 + host as u128
    }

    /// The master vocabulary stays resident. Each projection run retains its prefix and next state on the host.
    /// During measurement there can also be a warmup snapshot alongside the ordinary input and output buffers.
    fn projection_bytes(&self, variants: usize, prepared_bytes: usize) -> u128 {
        prepared_bytes as u128 + (2 * variants + 1) as u128 * self.cache_bytes as u128
    }

    /// Uploads one array at a time. Both floating projections convert their weights to the compute type before
    /// contraction. Doing that here avoids keeping full-precision expert masters during inference.
    fn upload(
        &self,
        handler: &XlaArrayHandler,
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

            // Release the decoded master before PJRT allocates any transfer staging for this array.
            drop(array);
            HostArray::new(r#type, bytes)?
        } else {
            array
        };
        let array = handler.deserialize(path, array)?;
        array.block_until_ready().map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })?;
        Ok(array)
    }
}

/// Parses the value of one command line option.
fn parse<T: std::str::FromStr>(name: &str, value: Option<String>) -> Result<T, Box<dyn Error>> {
    let value = value.ok_or_else(|| format!("option `{name}` needs a value"))?;
    value.parse().map_err(|_| format!("invalid value `{value}` for option `{name}`").into())
}

/// Encodes literal text without interpreting control strings or adding a conversation template.
fn encode_prompt(
    tokenizer: &impl Tokenizer,
    text: &str,
    vocabulary: usize,
    capacity: usize,
) -> Result<Vec<i32>, Box<dyn Error>> {
    let tokens = tokenizer.encode(text, SpecialTokenHandling::Literal)?;
    if tokens.is_empty() || tokens.len() > capacity || capacity > i32::MAX as usize {
        return Err("a prompt must be nonempty and fit in an i32-sized cache".into());
    }
    if tokens.iter().any(|&id| id as usize >= vocabulary) || tokenizer.decode(&tokens, false)? != text {
        return Err("the Mini tokenizer must recover the literal prompt using the decoder vocabulary".into());
    }
    Ok(tokens.into_iter().map(i32::try_from).collect::<Result<Vec<_>, _>>()?)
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
    handler: &XlaArrayHandler,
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
    let inputs = inputs.try_map_named_parameters(|path, array| handler.deserialize(path, array))?;
    let arguments = (decoder.clone(), inputs);
    let compute_type = configuration.compute_type();
    let function = CompiledFunction::<(Inkling2Decoder<ArrayType>, Inkling2Inputs<ArrayType>), ArrayType>::compile(
        |_, _, (decoder, inputs)| {
            Ok(if decoder.is_quantized() {
                decoder.logits(configuration, &QuantizedExpertProjector::new(compute_type), &inputs)?
            } else {
                decoder.logits(configuration, &FloatingExpertProjector::new(compute_type), &inputs)?
            })
        },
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
    if vocabulary == 0 || actual.is_empty() || !actual.len().is_multiple_of(vocabulary) {
        return Err("expected complete rows of vocabulary logits".into());
    }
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

/// Records bit mismatches, including signs of zero. Among equally large errors, report the earliest.
/// The ordinary comparison separately rejects non-finite or malformed rows.
fn exact_logits(actual: &[f32], expected: &[f32], report: &mut Value) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    let error = |index: usize| (f64::from(actual[index]) - f64::from(expected[index])).abs();
    let details = |index: usize| {
        json!({
            "index": index, "actual": actual[index], "expected": expected[index],
            "actual_bits": actual[index].to_bits(), "expected_bits": expected[index].to_bits(),
            "absolute_error": error(index),
        })
    };
    let mut count = 0;
    let mut first = None;
    let mut largest = None;
    for (index, (value, reference)) in actual.iter().zip(expected).enumerate() {
        if value.to_bits() != reference.to_bits() {
            count += 1;
            first.get_or_insert(index);
            if error(index).is_finite() && largest.is_none_or(|previous| error(index) > error(previous)) {
                largest = Some(index);
            }
        }
    }
    report["mismatched_logits"] = json!(count);
    report["first_mismatch"] = json!(first.map(details));
    report["largest_mismatch"] = json!(largest.map(details));
    count == 0
}

/// Reports paired measurements and nearest-rank percentiles in the original units.
fn timings(samples: &[u64]) -> Value {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let percentile = |p: usize| sorted[(p * sorted.len()).div_ceil(100) - 1];
    json!({"samples": samples, "p50": percentile(50), "p95": percentile(95), "p99": percentile(99)})
}

/// Locates the output projection by its checkpoint name, independent of the Rust parameter layout.
fn unembedding_path(configuration: &Inkling2Configuration) -> Result<ParameterPath, Box<dyn Error>> {
    Inkling2Decoder::specification(configuration)
        .named_parameters()
        .find(|(_, specification)| specification.name() == "model.llm.unembed.weight")
        .map(|(path, _)| path)
        .ok_or_else(|| "missing vocabulary projection".into())
}

/// Prepares exactly the usable vocabulary of one immutable decoder. Replacing the decoder requires another
/// preparation, even if every weight has the same type and shape as in the previous generation.
fn prepare_vocabulary(
    session: &Session,
    configuration: &Inkling2Configuration,
    decoder: &Inkling2Decoder<Array>,
    options: CompilationOptions,
    report: &mut Value,
) -> Result<Inkling2Decoder<Array>, Box<dyn Error>> {
    let unembedding = unembedding_path(configuration)?;
    let rows = configuration.usable_vocabulary_size();
    decoder.clone().try_map_named_parameters(|path, array| {
        if *path != unembedding {
            return Ok(array);
        }
        let start = Instant::now();
        let function = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, master| Ok(master.slice_axis(0, 0, rows, 1)?.convert_element_type(DataType::BF16)?),
            vec![],
            array.r#type().into_owned(),
            session,
            options.clone(),
        )?
        .into_executable();
        report["preparation_compile_seconds"] = json!(start.elapsed().as_secs_f64());
        let start = Instant::now();
        let prepared = function.execute_async(session, array).r#await()?;
        report["preparation_seconds"] = json!(start.elapsed().as_secs_f64());
        Ok(prepared)
    })
}

/// Changes the output projection without changing its type. The next run reuses the compiled steps
/// and starts from the original empty cache.
fn negate_vocabulary(
    session: &Session,
    configuration: &Inkling2Configuration,
    decoder: Inkling2Decoder<Array>,
    options: CompilationOptions,
) -> Result<Inkling2Decoder<Array>, Box<dyn Error>> {
    let unembedding = unembedding_path(configuration)?;
    decoder.try_map_named_parameters(|path, array| {
        if *path != unembedding {
            return Ok(array);
        }
        let negate = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, weight| Ok(Neg::neg(&weight)?),
            vec![],
            array.r#type().into_owned(),
            session,
            options.clone(),
        )?
        .into_executable();
        Ok(negate.execute_async(session, array).r#await()?)
    })
}

/// Takes the snapshots outside the timed window, including inactive slots, histories and lengths.
fn snapshot(cache: &Inkling2Cache<Array>) -> Result<Inkling2Cache<HostArray>, ryft_xla::Error> {
    cache.clone().try_map_parameters(|array| array.copy_to_host())
}

/// Tests the `BF16` histories and cache entries without converting the snapshot into another full cache.
fn finite_state(cache: &Inkling2Cache<HostArray>) -> bool {
    cache.parameters().all(|array| {
        array.r#type().data_type() == DataType::I32
            || array.storage_bytes().as_chunks::<2>().0.iter().all(|&bytes| bf16::from_ne_bytes(bytes).is_finite())
    })
}

/// Reports all differing cache arrays, including the first byte offset of each difference.
fn state_differences(actual: &Inkling2Cache<HostArray>, expected: &Inkling2Cache<HostArray>) -> Vec<Value> {
    if actual.parameter_structure() != expected.parameter_structure() {
        return vec![json!({"error": "different cache structures"})];
    }
    let mut differences = Vec::new();
    for ((path, output), reference) in actual.named_parameters().zip(expected.parameters()) {
        if output.r#type() != reference.r#type() {
            differences.push(json!({"path": path.to_string(), "error": "different cache types"}));
            continue;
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
    differences
}

/// Cancels publication after submission. The executable has no donated inputs or externally visible writes.
/// Drain the entire invocation before releasing its outputs. No result may replace the committed cache.
fn cancel<T, E>(pending: Execution<T, E>) -> Result<u64, E> {
    let start = Instant::now();
    drop(pending.r#await()?);
    Ok(start.elapsed().as_nanos() as u64)
}

/// Selects the compiler for the cache or projection kernels used by this variant.
fn step_options(
    session: &Session,
    options: CompilationOptions,
    variant: Variant,
) -> Result<CompilationOptions, Box<dyn Error>> {
    #[cfg(feature = "cutile")]
    if matches!(variant, Variant::Append | Variant::DirectShared | Variant::DirectGrouped) {
        return Ok(options.with_kernel_compiler_binding(ryft_experiments::inkling2_decode::binding(session.client())?));
    }
    #[cfg(not(feature = "cutile"))]
    let _ = (session, variant);
    Ok(options)
}

/// Stages the same decoder body for the timing and feedback paths.
fn stage_step(
    configuration: &Inkling2Configuration,
    (decoder, tokens, active, cache): StepInputs<ArrayCompilationTracer>,
    variant: Variant,
    projector: &impl ExpertProjector<ArrayCompilationTracer>,
) -> Result<StepOutputs<ArrayCompilationTracer>, ProgramError> {
    match variant {
        Variant::Ordinary | Variant::PreparedVocabulary => {
            decoder.decode_step(configuration, projector, &tokens, &active, &cache)
        }
        #[cfg(feature = "cutile")]
        Variant::Append => decoder.decode_step_with_append(
            configuration,
            projector,
            &tokens,
            &active,
            &cache,
            ryft_experiments::inkling2_decode::append,
        ),
        #[cfg(feature = "cutile")]
        Variant::DirectShared | Variant::DirectGrouped => {
            let direct = DirectExpertProjector::new(variant == Variant::DirectGrouped);
            decoder.decode_step(configuration, &direct, &tokens, &active, &cache)
        }
        #[cfg(not(feature = "cutile"))]
        _ => unreachable!("checked the feature before initializing XLA"),
    }
}

/// Compile selection separately so consuming logits on the device cannot change the decoder's `BF16` lowering. For
/// greedy decoding the maximum log probability is exactly the selected token's model log probability.
fn compile_greedy(
    session: &Session,
    decoder: Step,
    inputs: &StepInputs<Array>,
    options: CompilationOptions,
) -> Result<GreedyStep, Box<dyn Error>> {
    let logits = decoder.output_types()[0].clone();
    let select = CompiledFunction::<Selection<ArrayType>, Selection<ArrayType>>::compile(
        |_, _, (logits, prompt, forced): Selection<ArrayCompilationTracer>| {
            let next = logits.argmax(2)?;
            let score = logits.log_softmax(2)?.reduce_max(&[2])?;
            let feedback = forced.select(&prompt, &next)?;
            Ok((next, score, feedback))
        },
        vec![],
        (logits, inputs.1.r#type().into_owned(), inputs.2.r#type().into_owned()),
        session,
        options,
    )?;
    Ok(GreedyStep { decoder, select: select.into_executable() })
}

/// Chooses the first maximum independently on the host and normalizes in double precision.
fn greedy_reference(logits: &[f32]) -> Result<(i32, f64), Box<dyn Error>> {
    if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
        return Err("expected finite logits over a nonempty vocabulary".into());
    }
    let mut token = 0;
    for index in 1..logits.len() {
        if logits[index] > logits[token] {
            token = index;
        }
    }
    let maximum = f64::from(logits[token]);
    let normalizer = logits.iter().map(|&value| (f64::from(value) - maximum).exp()).sum::<f64>();
    Ok((token.try_into()?, -normalizer.ln()))
}

/// Prompt rows and prediction counts shared by the mixed batch and its serial control.
struct GreedyBatch<'a> {
    /// Each prompt ends at its row's prefix length, inclusive.
    rows: &'a [Vec<i32>],

    /// Number of prompt tokens before the one that yields the first prediction.
    lengths: &'a [usize],

    /// Number of predictions requested per row.
    steps: usize,
}

impl GreedyBatch<'_> {
    /// The last token of each prompt yields its first prediction. In later turns only the previous device
    /// prediction feeds the model. Finished rows stay inactive while the longest row completes.
    fn inputs(&self, turn: usize) -> Result<(HostArray, HostArray, HostArray), Box<dyn Error>> {
        let Self { rows, lengths, steps } = *self;
        let tokens = rows.iter().zip(lengths).map(|(row, &length)| if turn <= length { row[turn] } else { 0 });
        let active = lengths.iter().map(|&length| turn < length + steps);
        let forced = lengths.iter().map(|&length| turn <= length);
        Ok((
            HostArray::matrix(rows.len(), 1, tokens.collect())?,
            HostArray::matrix(rows.len(), 1, active.collect())?,
            HostArray::matrix(rows.len(), 1, forced.collect())?,
        ))
    }

    /// Verifies a mixed batch against one active row at a time. Keeping the static width also keeps the expert
    /// projection algorithm fixed. The serial path downloads full logits and uses only its own predictions.
    fn validate(
        &self,
        session: &Session,
        handler: &XlaArrayHandler,
        candidate: &GreedyStep,
        ordinary: &Step,
        inputs: &StepInputs<Array>,
    ) -> Result<Value, Box<dyn Error>> {
        let Self { rows, lengths, steps } = *self;
        let batch = rows.len();
        let turns = lengths.iter().max().unwrap() + steps;
        let mut tokens = vec![Vec::new(); batch];
        let mut scores = vec![Vec::new(); batch];
        let mut cache = inputs.3.clone();
        let (mut current, mut active, _) =
            self.inputs(0)?.try_map_named_parameters(|path, array| handler.deserialize(path, array))?;
        let mut drain_nanos = 0;
        let first_prediction = *lengths.iter().min().unwrap();
        for turn in 0..turns {
            let arguments = (inputs.0.clone(), current, active, cache);
            if turn == first_prediction {
                // Discard one submitted prediction before publishing it. The retry reads the very same inputs.
                drain_nanos = cancel(candidate.decoder.execute_async(session, arguments.clone()))?;
            }
            let (logits, updated) = candidate.decoder.execute_async(session, arguments).r#await()?;
            let (prompt, enabled, forced) =
                self.inputs(turn + 1)?.try_map_named_parameters(|path, array| handler.deserialize(path, array))?;
            let (next, score, feedback) =
                candidate.select.execute_async(session, (logits, prompt, forced)).r#await()?;
            if turn >= first_prediction {
                let ids = next.copy_to_host()?.elements::<i32>()?;
                let values = score.copy_to_host()?.elements::<f32>()?;
                for (row, &length) in lengths.iter().enumerate() {
                    if (length..length + steps).contains(&turn) {
                        tokens[row].push(ids[row]);
                        scores[row].push(values[row]);
                    }
                }
            }
            current = feedback;
            active = enabled;
            cache = updated;
        }
        let actual = snapshot(&cache)?;
        drop(cache);
        let computed = actual.lengths().elements::<i32>()?;
        if !computed.iter().zip(lengths).all(|(&count, &length)| count as usize == length + steps) {
            return Err("the greedy cache lengths do not match the committed inputs".into());
        }
        let mut reference = inputs.3.clone();
        let mut max_error = 0.0f64;
        for (row, &length) in lengths.iter().enumerate() {
            let active = HostArray::matrix(batch, 1, (0..batch).map(|index| index == row).collect())?
                .try_map_named_parameters(|path, array| handler.deserialize(path, array))?;
            let mut prompt = rows[row][..=length].iter().copied();
            let mut token = 0;
            for turn in 0..length + steps {
                let mut ids = vec![0i32; batch];
                ids[row] = prompt.next().unwrap_or(token);
                let ids = HostArray::matrix(batch, 1, ids)?
                    .try_map_named_parameters(|path, array| handler.deserialize(path, array))?;
                let arguments = (inputs.0.clone(), ids, active.clone(), reference);
                let (result, updated) = ordinary.execute_async(session, arguments).r#await()?;
                reference = updated;
                if turn >= length {
                    let logits = result.copy_to_host()?.elements::<f32>()?;
                    let width = logits.len() / batch;
                    let (id, score) = greedy_reference(&logits[row * width..(row + 1) * width])?;
                    let index = turn - length;
                    let error = (f64::from(scores[row][index]) - score).abs();
                    if id != tokens[row][index] || !error.is_finite() || error > 2e-5 {
                        return Err(format!(
                            "greedy mismatch at row {row}, prediction {index}, expected {id} ({score}), \
                             got {} ({})",
                            tokens[row][index], scores[row][index]
                        )
                        .into());
                    }
                    max_error = max_error.max(error);
                    token = id;
                }
            }
        }
        let differences = state_differences(&actual, &snapshot(&reference)?);
        if !differences.is_empty() {
            return Err(format!("greedy cache differs from serial execution at {}", differences[0]).into());
        }
        Ok(json!({
            "tokens": tokens, "model_log_probabilities": scores, "max_log_probability_error": max_error,
            "computed_lengths": computed, "cancel_drain_ns": drain_nanos, "turns": turns,
            "serial_cache_exact": true, "serial_tokens_exact": true,
            "prediction_download_bytes": (turns - first_prediction) * batch * (size_of::<i32>() + size_of::<f32>()),
        }))
    }
}

/// Compiles one shape. The implementation choice is static and the current lengths are resident arguments.
fn compile_step(
    session: &Session,
    configuration: &Inkling2Configuration,
    inputs: &StepInputs<Array>,
    options: CompilationOptions,
    variant: Variant,
) -> Result<Step, Box<dyn Error>> {
    let options = step_options(session, options, variant)?;
    let compute_type = configuration.compute_type();
    let function = CompiledFunction::<StepInputs<ArrayType>, StepOutputs<ArrayType>>::compile(
        |_, _, inputs| {
            Ok(if inputs.0.is_quantized() {
                stage_step(configuration, inputs, variant, &QuantizedExpertProjector::new(compute_type))?
            } else {
                stage_step(configuration, inputs, variant, &FloatingExpertProjector::new(compute_type))?
            })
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
    check_state: bool,
    report: &mut Value,
) -> Result<(Vec<f32>, Inkling2Cache<Array>), Box<dyn Error>> {
    let (logits, state) = function.execute_async(session, inputs.clone()).r#await()?;
    let warm_state = check_state.then(|| snapshot(&state)).transpose()?;
    let warm = logits.copy_to_host()?.elements::<f32>()?;
    if !check_state && !warm.iter().all(|value| value.is_finite()) {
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
    let result = comparison(&actual, &warm, vocabulary);
    if let Some(warm_state) = warm_state {
        report["repeatable_state"] = json!(state_differences(&snapshot(&cache)?, &warm_state).is_empty());
        let bits = |value: &f32| value.to_bits();
        report["repeatable_logits"] = json!(actual.iter().map(bits).eq(warm.iter().map(bits)));
        report["warmup_comparison"] = result.unwrap_or_else(|error| json!({"error": error.to_string()}));
    } else {
        report["warmup_comparison"] = result?;
    }
    Ok((actual, cache))
}

/// Compares every variant even if the ordinary executable ran last or a previous candidate failed.
/// The full sequence may have a different reduction order. Its comparison is diagnostic. Acceptance requires
/// finite, repeatable outputs, unchanged inputs, ordinary cache bytes and agreement on every greedy token.
/// Both focused expert comparisons additionally require identical logit bits.
fn compare_projections(
    mode: ProjectionComparison,
    observations: &[Observation],
    reference: Option<&[f32]>,
    lengths: &[usize],
    vocabulary: usize,
    report: &mut Value,
) -> Result<bool, Box<dyn Error>> {
    let ordinary = observations.iter().find(|row| row.variant == Variant::Ordinary).ok_or("missing ordinary step")?;
    let prefix = lengths.iter().map(|&length| length as i32).collect::<Vec<_>>();
    let next = prefix.iter().map(|length| length + 1).collect::<Vec<_>>();
    let target_ns = if lengths.len() == 1 { 100_000_000 } else { 250_000_000 };
    report["p95_target_ns"] = json!(target_ns);
    let mut valid = true;
    for observation in observations {
        let mut entry = observation.report.clone();
        let compare = |expected: &[f32]| {
            comparison(&observation.logits, expected, vocabulary)
                .unwrap_or_else(|error| json!({"error": error.to_string()}))
        };
        entry["ordinary_comparison"] = compare(&ordinary.logits);
        let logits_match = mode == ProjectionComparison::All
            || exact_logits(&observation.logits, &ordinary.logits, &mut entry["ordinary_comparison"]);
        if let Some(reference) = reference {
            entry["reference_comparison"] = compare(reference);
        }
        let before = state_differences(&observation.prefix, &ordinary.prefix);
        let after = state_differences(&observation.next, &ordinary.next);
        entry["prefix_state_equal"] = json!(before.is_empty());
        entry["prefix_differences"] = json!(before);
        entry["ordinary_state_equal"] = json!(after.is_empty());
        entry["state_differences"] = json!(after);
        let observed = observation.next.lengths().elements::<i32>()?;
        entry["next_lengths"] = json!(observed);
        let finite = observation.logits.iter().all(|x| x.is_finite())
            && finite_state(&observation.prefix)
            && finite_state(&observation.next);
        entry["finite"] = json!(finite);
        let passed = finite
            && logits_match
            && entry["repeatable_logits"] == true
            && entry["repeatable_state"] == true
            && entry["preserved_prefix"] == true
            && entry["cancellation_preserved_prefix"] == true
            && entry["ordinary_comparison"]["greedy_matches"] == lengths.len()
            && before.is_empty()
            && after.is_empty()
            && observation.prefix.lengths().elements::<i32>()? == prefix
            && observed == next;
        entry["valid"] = json!(passed);
        valid &= passed;

        // These per-process screens exclude compilation, preparation, validation and cancellation. Selecting a
        // candidate also requires a second, independently ordered run and comparison against packed controls.
        let latency = |row: &Value, percentile: &str| row["total_ns"][percentile].as_f64().unwrap();
        let p50 = latency(&entry, "p50");
        let p95 = latency(&entry, "p95");
        entry["timing_screen"] = json!({
            "p95_within_target": p95 <= f64::from(target_ns),
            "median_gain_at_least_10_percent": p50 <= 0.9 * latency(&ordinary.report, "p50"),
            "p95_regression_at_most_5_percent": p95 <= 1.05 * latency(&ordinary.report, "p95"),
        });
        report["variants"][observation.variant.name()] = entry;
    }
    report["valid"] = json!(valid);
    Ok(valid)
}

/// Runs one workload, writing progress to standard error and the report as one JSON object to standard output.
fn main() -> Result<(), Box<dyn Error>> {
    let mut platform = Platform::Auto;
    let mut configuration_file = None;
    let mut checkpoint = None;
    let mut mini = None;
    let mut quantized = false;
    let mut nvfp4_layers = None;
    let mut compute_type = DataType::BF16;
    let mut precision = None;
    let mut batch = None;
    let mut capacity = 16;
    let mut lengths = None;
    let mut prompts = Vec::new();
    let mut shared = 0;
    let mut seed = 0;
    let mut samples = 16;
    let mut greedy_steps = None;
    let mut refresh_output = false;
    let mut append_kernel = false;
    let mut projections = None;
    let mut reverse = false;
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
            "--quantized" => quantized = true,
            "--nvfp4-layers" => nvfp4_layers = Some(parse::<usize>(&argument, arguments.next())?),
            "--compute-type" => {
                compute_type = match parse::<String>(&argument, arguments.next())?.as_str() {
                    "bf16" => DataType::BF16,
                    "f32" => DataType::F32,
                    value => return Err(format!("unknown compute data type `{value}`").into()),
                };
            }
            "--f32-dot-precision" => {
                precision = Some(match parse::<String>(&argument, arguments.next())?.as_str() {
                    "default" => DotInputPrecision::Default,
                    "high" => DotInputPrecision::High,
                    "highest" => DotInputPrecision::Highest,
                    value => return Err(format!("unknown F32 dot precision `{value}`").into()),
                });
            }
            "--batch-size" => batch = Some(parse::<usize>(&argument, arguments.next())?),
            "--capacity" => capacity = parse(&argument, arguments.next())?,
            "--prefix-lengths" => lengths = Some(parse::<String>(&argument, arguments.next())?),
            "--prompt" => prompts.push(parse::<String>(&argument, arguments.next())?),
            "--shared-prefix" => shared = parse(&argument, arguments.next())?,
            "--seed" => seed = parse(&argument, arguments.next())?,
            "--samples" => samples = parse(&argument, arguments.next())?,
            "--greedy-steps" => greedy_steps = Some(parse::<usize>(&argument, arguments.next())?),
            "--refresh-output" => refresh_output = true,
            "--append-kernel" => append_kernel = true,
            "--compare-projections" | "--compare-gate-up" | "--compare-down" => {
                let mode = match argument.as_str() {
                    "--compare-gate-up" => ProjectionComparison::GateUp,
                    "--compare-down" => ProjectionComparison::Down,
                    _ => ProjectionComparison::All,
                };
                if projections.is_some_and(|previous| previous != mode) {
                    return Err(
                        "choose only one of `--compare-projections`, `--compare-gate-up` and `--compare-down`".into()
                    );
                }
                projections = Some(mode);
            }
            "--reverse" => reverse = true,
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

    if quantized && checkpoint.is_none() && mini.is_none() {
        return Err("option `--quantized` requires `--mini` or `--checkpoint`".into());
    }
    if nvfp4_layers.is_some() && (!quantized || mini.is_some()) {
        return Err("option `--nvfp4-layers` requires a custom checkpoint with `--quantized`".into());
    }
    if quantized && projections.is_some() {
        return Err("projection comparisons require floating expert weights".into());
    }
    if refresh_output && greedy_steps.is_none() {
        return Err("option `--refresh-output` requires `--greedy-steps`".into());
    }
    if greedy_steps.is_some() && (skip_reference || projections.is_some()) {
        return Err("greedy validation requires its serial reference and a separate run from projections".into());
    }
    if samples == 0 {
        return Err("expected at least one timed sample".into());
    }
    if reverse && projections.is_none() {
        return Err(
            "option `--reverse` requires `--compare-projections`, `--compare-gate-up` or `--compare-down`".into()
        );
    }
    if projections.is_some() && append_kernel {
        return Err("projection and append comparisons require separate runs".into());
    }
    if projections.is_some() && (!cfg!(feature = "cutile") || compute_type != DataType::BF16) {
        return Err("projection comparisons require the cutile feature and bf16".into());
    }
    if (append_kernel || projections.is_some()) && !estimate_only {
        if !cfg!(feature = "cutile") || platform != Platform::Cuda || compute_type != DataType::BF16 {
            return Err("kernel comparisons require the cutile feature, CUDA and bf16".into());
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
    let mut configuration = if let Some(directory) = &mini {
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
    if let Some(count) = nvfp4_layers {
        configuration = configuration.with_nvfp4_layer_count(count);
    }
    configuration.validate()?;
    let batch = batch.unwrap_or_else(|| prompts.len().max(1));
    let mut encoded = None;
    let lengths = if prompts.is_empty() {
        prefixes(batch, capacity, lengths.as_deref().unwrap_or("3"), shared)?
    } else {
        let directory = mini.as_ref().ok_or("literal prompts require the Mini tokenizer")?;
        if batch != prompts.len() || greedy_steps.is_none() || lengths.is_some() || shared != 0 {
            return Err("pass one prompt per row with --greedy-steps and omit synthetic prefix options".into());
        }
        let tokenizer = HuggingFaceTokenizer::from_file(directory.join("tokenizer.json"))?;
        let rows = prompts
            .iter()
            .map(|text| encode_prompt(&tokenizer, text, configuration.usable_vocabulary_size(), capacity))
            .collect::<Result<Vec<_>, _>>()?;
        let lengths = rows.iter().map(|row| row.len() - 1).collect::<Vec<_>>();
        encoded = Some(rows);
        lengths
    };
    let storage = Storage::new(&configuration, batch, capacity, quantized)?;
    let mut budget_bytes = storage.budget_bytes(append_kernel, checkpoint.is_none());
    #[cfg(feature = "cutile")]
    let direct = DirectExpertProjector::supports(&configuration, batch);
    #[cfg(not(feature = "cutile"))]
    let direct = false;
    let variants = projections.map(|mode| mode.variants(direct, reverse)).transpose()?.unwrap_or_default();
    let vocabulary = configuration.usable_vocabulary_size();
    let prepared_bytes = if variants.contains(&Variant::PreparedVocabulary) {
        vocabulary * configuration.hidden_size() * size_of::<bf16>()
    } else {
        0
    };
    if projections.is_some() {
        budget_bytes += storage.projection_bytes(variants.len(), prepared_bytes);
    }
    if greedy_steps.is_some() {
        // The initial cache stays live alongside two serial buffers and the host copy of the candidate.
        budget_bytes += (if append_kernel { 1 } else { 2 }) * storage.cache_bytes as u128;
        if refresh_output {
            budget_bytes += (configuration.vocabulary_size() * configuration.hidden_size() * size_of::<f32>()) as u128;
        }
    }
    if !estimate_only && budget_bytes > (memory_budget_mib as u128) << 20 {
        return Err(format!("parameters and caches require {budget_bytes} bytes, exceeding the memory budget").into());
    }
    if greedy_steps.is_some_and(|steps| steps == 0 || lengths.iter().any(|&length| steps > capacity - length)) {
        return Err("greedy steps must be positive and fit after every prefix".into());
    }
    // The append comparison includes `F32` attention contractions in both `BF16` decoders. Preserve the original
    // arithmetic for standalone `BF16` and projection benchmarks unless the caller requests a matching control.
    let precision = precision.unwrap_or(if compute_type == DataType::F32 || append_kernel {
        DotInputPrecision::Highest
    } else {
        DotInputPrecision::Default
    });
    let mut report = json!({
        "f32_dot_precision": precision.to_string(),
        "configuration": configuration_file,
        "configuration_values": format!("{configuration:?}"),
        "checkpoint": checkpoint,
        "revision": mini.as_ref().map(|_| inkling_2_mini_manifest().revision().to_string()),
        "compute_type": compute_type.to_string(),
        "quantized": quantized,
        "physical_layers": configuration.layer_count(),
        "layer_visits": configuration.layer_schedule().len(),
        "batch_size": batch, "capacity": capacity, "prefix_lengths": lengths, "shared_prefix": shared,
        "samples": samples, "skip_reference": skip_reference,
        "seed": seed, "append_kernel": append_kernel, "memory_budget_mib": memory_budget_mib,
        "weight_bytes": storage.weight_bytes, "cache_bytes": storage.cache_bytes,
        "budgeted_bytes": budget_bytes,
        "bf16_expert_projections": storage.bf16_projections.len(),
    });
    if let Some(steps) = greedy_steps {
        report["greedy_steps"] = json!(steps);
        report["refresh_output"] = json!(refresh_output);
        report["samples"] = json!(0);
    } else if append_kernel {
        report["require_exact_logits"] = json!(true);
    }
    if let Some(mode) = projections {
        report["projection_order"] = json!(variants.iter().map(|variant| variant.name()).collect::<Vec<_>>());
        report["direct_eligible"] = json!(direct);
        report["prepared_vocabulary_bytes"] = json!(prepared_bytes);
        if mode != ProjectionComparison::All {
            report["require_exact_logits"] = json!(true);
        } else {
            report["prepared_vocabulary_shape"] = json!([vocabulary, configuration.hidden_size()]);
        }
        if direct {
            // Logical payload per step, independent of tiling, caching and compiler-generated temporaries.
            let routes = configuration.layer_schedule().len() * configuration.experts_per_token();
            let matrix_bytes = routes * configuration.hidden_size() * configuration.expert_size() * size_of::<bf16>();
            report["logical_route_index_bytes"] = json!(routes * size_of::<i32>());
            report["logical_selected_gate_up_bytes"] = json!(2 * matrix_bytes);
            report["logical_selected_down_bytes"] = json!(matrix_bytes);
        }
    }
    if estimate_only {
        println!("{report}");
        return Ok(());
    }
    let builder = Session::builder()
        .platform(platform)
        .compilation_options(SessionCompilationOptions::new().with_default_f32_dot_precision(precision));
    #[cfg(feature = "cutile")]
    let builder = if append_kernel || projections.is_some() {
        // SAFETY: This private session only runs the decoder and verified kernels compiled in this process.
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
    let handler = XlaArrayHandler::new(&session, mesh.clone());
    let start = Instant::now();
    let upload = |path: &ParameterPath, array| storage.upload(&handler, path, array);
    let decoder = if let Some(path) = &checkpoint {
        if mini.is_some() {
            inkling_2_mini_manifest().validate_file(INKLING_2_MINI_CHECKPOINT_FILE, path)?;
        }
        let checkpoint = SafetensorsCheckpoint::open(path)?;
        let importer = Inkling2Importer::new(configuration.clone());
        if quantized {
            importer.import_quantized(&checkpoint, upload)?
        } else {
            importer.import(&checkpoint, upload)?
        }
    } else {
        Inkling2Decoder::random(&configuration, seed)?.try_map_named_parameters(upload)?
    };
    report["load_seconds"] = json!(start.elapsed().as_secs_f64());
    eprintln!("loaded weights in {:.3} s", start.elapsed().as_secs_f64());

    let rows = match encoded {
        Some(rows) => rows,
        None => sequences(&configuration, &lengths, shared, seed)?,
    };
    let cache = Inkling2Cache::zeros(&configuration, batch, capacity)?;
    let (tokens, active) = step_inputs(&rows, &lengths, None)?;
    report["step_tokens"] = json!(tokens.elements::<i32>()?);
    let (tokens, active, cache) =
        (tokens, active, cache).try_map_named_parameters(|path, array| handler.deserialize(path, array))?;
    let mut inputs = (decoder, tokens, active, cache);
    let options = CompilationOptions::new(mesh);
    if let Some(steps) = greedy_steps {
        // Preserve the exact inputs for independent full-sequence replay.
        let prompts = rows.iter().zip(&lengths).map(|(row, &length)| &row[..=length]).collect::<Vec<_>>();
        report["prompts"] = json!(prompts);
        let ordinary = compile_step(&session, &configuration, &inputs, options.clone(), Variant::Ordinary)?;
        let decoder = if append_kernel {
            compile_step(&session, &configuration, &inputs, options.clone(), Variant::Append)?
        } else {
            ordinary.clone()
        };
        let candidate = compile_greedy(&session, decoder, &inputs, options.clone())?;
        let batch = GreedyBatch { rows: &rows, lengths: &lengths, steps };
        report["greedy"] = batch.validate(&session, &handler, &candidate, &ordinary, &inputs)?;
        if refresh_output {
            inputs.0 = negate_vocabulary(&session, &configuration, inputs.0, options)?;
            report["refreshed_greedy"] = batch.validate(&session, &handler, &candidate, &ordinary, &inputs)?;
            report["changed_predictions"] = json!(report["greedy"]["tokens"] != report["refreshed_greedy"]["tokens"]);
        }
        println!("{report}");
        return Ok(());
    }
    let empty_cache = || {
        Inkling2Cache::zeros(&configuration, batch, capacity)?
            .try_map_named_parameters(|path, array| handler.deserialize(path, array))
    };
    let advance_prefix = |step: &Step, inputs: &mut StepInputs<Array>| -> Result<(), Box<dyn Error>> {
        for position in 0..*lengths.iter().max().unwrap() {
            let (tokens, active) = step_inputs(&rows, &lengths, Some(position))?
                .try_map_named_parameters(|path, array| handler.deserialize(path, array))?;
            let arguments = (inputs.0.clone(), tokens, active, inputs.3.clone());
            inputs.3 = step.execute_async(&session, arguments).r#await()?.1;
        }
        Ok(())
    };
    if let Some(mode) = projections {
        let ordinary = inputs.0.clone();
        let prepared = if variants.contains(&Variant::PreparedVocabulary) {
            prepare_vocabulary(&session, &configuration, &ordinary, options.clone(), &mut report)?
        } else {
            ordinary.clone()
        };
        let mut observations = Vec::with_capacity(variants.len());
        for variant in variants {
            let mut entry = json!({});
            if !observations.is_empty() {
                drop(inputs.3);
                inputs.3 = empty_cache()?;
            }
            inputs.0 = if variant == Variant::PreparedVocabulary { prepared.clone() } else { ordinary.clone() };
            let start = Instant::now();
            let function = compile_step(&session, &configuration, &inputs, options.clone(), variant)?;
            entry["compile_seconds"] = json!(start.elapsed().as_secs_f64());
            eprintln!("compiled {} in {:.3} s", variant.name(), start.elapsed().as_secs_f64());
            let start = Instant::now();
            advance_prefix(&function, &mut inputs)?;
            entry["prefix_seconds"] = json!(start.elapsed().as_secs_f64());
            let prefix = snapshot(&inputs.3)?;
            let (logits, cache) = measure(&session, &function, &inputs, vocabulary, samples, true, &mut entry)?;
            let next = snapshot(&cache)?;
            drop(cache);
            entry["preserved_prefix"] = json!(state_differences(&snapshot(&inputs.3)?, &prefix).is_empty());
            let drain = cancel(function.execute_async(&session, inputs.clone()))?;
            entry["cancellation_drain_ns"] = json!(drain);
            entry["cancellation_preserved_prefix"] =
                json!(state_differences(&snapshot(&inputs.3)?, &prefix).is_empty());
            observations.push(Observation { variant, report: entry, logits, prefix, next });
        }
        let expected = (!skip_reference)
            .then(|| reference(&session, &handler, &configuration, &ordinary, &rows, &lengths))
            .transpose()?;
        let valid = compare_projections(mode, &observations, expected.as_deref(), &lengths, vocabulary, &mut report)?;
        println!("{report}");
        if !valid {
            return Err("one or more projection variants failed validation".into());
        }
        return Ok(());
    }

    let start = Instant::now();
    let variant = if append_kernel { Variant::Append } else { Variant::Ordinary };
    let function = compile_step(&session, &configuration, &inputs, options.clone(), variant)?;
    report["compile_seconds"] = json!(start.elapsed().as_secs_f64());
    eprintln!("compiled step in {:.3} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    advance_prefix(&function, &mut inputs)?;
    report["prefix_seconds"] = json!(start.elapsed().as_secs_f64());
    let (actual, cache) = measure(&session, &function, &inputs, vocabulary, samples, false, &mut report)?;
    let prefix = lengths.iter().map(|&length| length as i32).collect::<Vec<_>>();
    let next = cache.lengths().copy_to_host()?.elements::<i32>()?;
    if inputs.3.lengths().copy_to_host()?.elements::<i32>()? != prefix
        || next != prefix.iter().map(|length| length + 1).collect::<Vec<_>>()
    {
        return Err("the resident prefix changed or an active row did not advance exactly once".into());
    }
    report["next_lengths"] = json!(next);
    let mut logits_equal = true;
    if append_kernel {
        // An incorrect write while building the prefix would contaminate both sides of a comparison that
        // starts from the same populated cache. Rebuild the ordinary prefix from empty storage instead.
        let ordinary = compile_step(&session, &configuration, &inputs, options, Variant::Ordinary)?;
        drop(inputs.3);
        inputs.3 = empty_cache()?;
        advance_prefix(&ordinary, &mut inputs)?;
        let (expected, expected_cache) =
            measure(&session, &ordinary, &inputs, vocabulary, samples, false, &mut report["ordinary"])?;
        report["ordinary_comparison"] = comparison(&actual, &expected, vocabulary)?;
        logits_equal = exact_logits(&actual, &expected, &mut report["ordinary_comparison"]);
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
    if !logits_equal {
        return Err("the cuTile and ordinary steps produced different logits".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::io::Cursor;
    use std::sync::Arc;

    use pretty_assertions::assert_eq;
    use ryft_checkpoints::write_safetensors;
    use ryft_core::ReferenceCompletion;

    use super::*;

    /// Two short layers with projection depths that support both quantized formats.
    fn test_configuration() -> Inkling2Configuration {
        let json = r#"{"text_config": {
            "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 64, "unpadded_vocab_size": 60,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2, "swa_head_dim": 8, "d_rel": 4, "rel_extent": 6, "sliding_window_size": 4,
            "local_layer_ids": [0], "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06, "qk_l2_clip_threshold": 2.5, "rel_l2_clip_threshold": 1.5,
            "sconv_kernel_size": 4, "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 32, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 8.0
        }}"#;
        Inkling2Configuration::from_json(json).unwrap().with_compute_type(DataType::F32)
    }

    /// Creates one passing observation per variant with the ordinary reference deliberately last.
    fn observations(mode: ProjectionComparison) -> Vec<Observation> {
        let prefix = Inkling2Cache::zeros(&Inkling2Configuration::reduced(), 1, 2).unwrap();
        let mut next = prefix.clone();
        *next.parameters_mut().next().unwrap() = HostArray::matrix(1, 1, vec![1i32]).unwrap();
        mode.variants(true, true)
            .unwrap()
            .into_iter()
            .map(|variant| Observation {
                variant,
                report: json!({
                    "total_ns": {"p50": 50, "p95": 100},
                    "repeatable_logits": true,
                    "repeatable_state": true,
                    "preserved_prefix": true,
                    "cancellation_preserved_prefix": true,
                }),
                logits: vec![0.0, 1.0],
                prefix: prefix.clone(),
                next: next.clone(),
            })
            .collect()
    }

    #[test]
    fn test_projection_comparison_variants() {
        let all = ProjectionComparison::All;
        let order = [Variant::Ordinary, Variant::DirectShared, Variant::DirectGrouped, Variant::PreparedVocabulary];
        assert_eq!(all.variants(true, false).unwrap(), order);
        assert_eq!(all.variants(true, true).unwrap(), order.into_iter().rev().collect::<Vec<_>>());
        assert_eq!(all.variants(false, false).unwrap(), [Variant::Ordinary, Variant::PreparedVocabulary]);
        assert_eq!(all.variants(false, true).unwrap(), [Variant::PreparedVocabulary, Variant::Ordinary]);
        let pair = ProjectionComparison::GateUp;
        assert_eq!(pair.variants(true, false).unwrap(), [Variant::Ordinary, Variant::DirectShared]);
        assert_eq!(pair.variants(true, true).unwrap(), [Variant::DirectShared, Variant::Ordinary]);
        assert_eq!(
            pair.variants(false, false).unwrap_err().to_string(),
            "option `--compare-gate-up` requires a supported single-row decoder",
        );
        let down = ProjectionComparison::Down;
        assert_eq!(down.variants(true, false).unwrap(), order[..3]);
        assert_eq!(
            down.variants(true, true).unwrap(),
            [Variant::DirectGrouped, Variant::DirectShared, Variant::Ordinary]
        );
        assert_eq!(
            down.variants(false, false).unwrap_err().to_string(),
            "option `--compare-down` requires a supported single-row decoder",
        );
    }

    #[test]
    fn test_storage_new() {
        let configuration = Inkling2Configuration::reduced();
        let storage = Storage::new(&configuration, 2, 16, false).unwrap();
        let cache = Inkling2Cache::zeros(&configuration, 2, 16).unwrap();
        assert_eq!(storage.cache_bytes, cache.parameters().map(|array| array.storage_bytes().len()).sum::<usize>());
        assert_eq!(storage.bf16_projections.len(), 2 * configuration.layer_count());
        let configuration = configuration.with_compute_type(DataType::F32);
        let f32_storage = Storage::new(&configuration, 2, 16, false).unwrap();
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
    fn test_storage_new_quantized() {
        let configuration = Inkling2Configuration::reduced();
        let floating = Storage::new(&configuration, 2, 16, false).unwrap();
        let quantized = Storage::new(&configuration, 2, 16, true).unwrap();

        // Each of the first 20 layers has two outer scales per expert. Both projections in the last four layers need
        // only one scale byte for each block of 32 weights.
        let elements = 16 * 3 * 128 * 64;
        let nvfp4 = elements / 2 + elements / 16 + 2 * 16 * size_of::<f32>();
        let mxfp8 = elements + elements / 32;
        let other = floating.weight_bytes - 24 * elements * size_of::<bf16>();
        assert_eq!(quantized.weight_bytes, other + 20 * nvfp4 + 4 * mxfp8);
        assert_eq!(quantized.cache_bytes, floating.cache_bytes);
        assert_eq!(quantized.master_bytes, 0);
        assert!(quantized.bf16_projections.is_empty());
    }

    #[test]
    fn test_storage_budget_bytes() {
        let storage = Storage { bf16_projections: HashSet::new(), weight_bytes: 10, master_bytes: 18, cache_bytes: 2 };
        assert_eq!(storage.budget_bytes(false, false), 14);
        assert_eq!(storage.budget_bytes(true, false), 16);
        assert_eq!(storage.budget_bytes(true, true), 34);
    }

    #[test]
    fn test_storage_projection_bytes() {
        let storage = Storage { bf16_projections: HashSet::new(), weight_bytes: 10, master_bytes: 18, cache_bytes: 2 };
        assert_eq!(storage.projection_bytes(4, 8), 26);
        assert_eq!(storage.projection_bytes(2, 8), 18);
        assert_eq!(storage.projection_bytes(2, 0), 10);
    }

    #[test]
    fn test_encode_prompt() {
        let definition = json!({
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
        });
        let tokenizer = HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap();
        assert_eq!(encode_prompt(&tokenizer, "ab", 2, 2).unwrap(), [0, 1]);
        for text in ["", "aba"] {
            assert_eq!(
                encode_prompt(&tokenizer, text, 2, 2).unwrap_err().to_string(),
                "a prompt must be nonempty and fit in an i32-sized cache",
            );
        }
        assert_eq!(
            encode_prompt(&tokenizer, "b", 1, 2).unwrap_err().to_string(),
            "the Mini tokenizer must recover the literal prompt using the decoder vocabulary",
        );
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
        for (values, vocabulary) in [(&[][..], 2), (&[0.0][..], 0), (&[1.0, 2.0, 3.0][..], 2)] {
            assert_eq!(
                comparison(values, values, vocabulary).unwrap_err().to_string(),
                "expected complete rows of vocabulary logits",
            );
        }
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
    fn test_exact_logits() {
        let mut report = json!({});
        assert!(exact_logits(&[1.0, -0.0], &[1.0, -0.0], &mut report));
        assert_eq!(report, json!({"mismatched_logits": 0, "first_mismatch": null, "largest_mismatch": null}));
        assert!(!exact_logits(&[1.0, -0.0, 4.0, 2.0], &[1.0, 0.0, 2.0, 4.0], &mut report));
        assert_eq!(report["mismatched_logits"], 3);
        assert_eq!(report["first_mismatch"]["index"], 1);
        assert_eq!(report["first_mismatch"]["expected_bits"], 0);
        assert_eq!(report["first_mismatch"]["actual_bits"], (-0.0f32).to_bits());
        assert_eq!(report["first_mismatch"]["absolute_error"], 0.0);
        assert_eq!(report["largest_mismatch"]["index"], 2);
        assert_eq!(report["largest_mismatch"]["absolute_error"], 2.0);
        assert!(!exact_logits(&[1.0], &[1.0, 2.0], &mut report));
    }

    #[test]
    fn test_timings() {
        assert_eq!(timings(&[3, 2, 4, 1]), json!({"samples": [3, 2, 4, 1], "p50": 2, "p95": 4, "p99": 4}));
    }

    #[test]
    fn test_prepare_vocabulary() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone());
        let configuration = Inkling2Configuration::reduced();
        let options = CompilationOptions::new(mesh);
        let mut report = json!({});
        let decoder = Inkling2Decoder::random(&configuration, 0)
            .unwrap()
            .try_map_named_parameters(|path, array| handler.deserialize(path, array))
            .unwrap();
        let unembedding = |decoder: &Inkling2Decoder<Array>| {
            let (_, array) = decoder.named_parameters().find(|(path, _)| path.to_string() == "$.unembedding").unwrap();
            array.copy_to_host().unwrap()
        };
        let master = unembedding(&decoder);
        let first = prepare_vocabulary(&session, &configuration, &decoder, options.clone(), &mut report).unwrap();
        let replacement = decoder
            .clone()
            .try_map_named_parameters(|path, array| {
                if path.to_string() == "$.unembedding" {
                    handler.deserialize(path, HostArray::matrix(512, 128, vec![0.25f32; 512 * 128]).unwrap())
                } else {
                    Ok(array)
                }
            })
            .unwrap();
        let second = prepare_vocabulary(&session, &configuration, &replacement, options, &mut report).unwrap();
        let expected = master.slice_axis(0, 0, 500, 1).unwrap().convert_element_type(DataType::BF16).unwrap();
        assert_eq!(unembedding(&decoder), master);
        assert_eq!(unembedding(&first), expected);
        assert_eq!(unembedding(&second), HostArray::matrix(500, 128, vec![bf16::from_f32(0.25); 500 * 128]).unwrap());
        assert!(report["preparation_compile_seconds"].is_number());
        assert!(report["preparation_seconds"].is_number());
    }

    #[test]
    fn test_finite_state() {
        let mut cache = Inkling2Cache::zeros(&Inkling2Configuration::reduced(), 1, 2).unwrap();
        assert!(finite_state(&cache));
        cache.parameters_mut().last().unwrap().storage_bytes_mut()[..2].copy_from_slice(&bf16::NAN.to_ne_bytes());
        assert!(!finite_state(&cache));
    }

    #[test]
    fn test_state_differences() {
        let configuration = Inkling2Configuration::reduced();
        let expected = Inkling2Cache::zeros(&configuration, 1, 2).unwrap();
        let mut actual = expected.clone();
        assert!(state_differences(&actual, &expected).is_empty());
        actual.parameters_mut().next().unwrap().storage_bytes_mut()[0] = 1;
        actual.parameters_mut().last().unwrap().storage_bytes_mut()[4..6].fill(2);
        let differences = state_differences(&actual, &expected);
        assert_eq!(differences.len(), 2);
        assert_eq!(
            differences[0],
            json!({"path": "$.lengths", "first_byte": 0, "different_bytes": 1, "actual": 1, "expected": 0}),
        );
        assert_eq!(differences[1]["first_byte"], 4);
        assert_eq!(differences[1]["different_bytes"], 2);
        let larger = Inkling2Cache::zeros(&configuration, 1, 3).unwrap();
        assert_eq!(state_differences(&larger, &expected)[0]["error"], "different cache types");
    }

    #[test]
    fn test_cancel() {
        let submitted = Arc::new(1);
        cancel(Execution::ready(Ok::<_, String>(submitted.clone()))).unwrap();
        assert_eq!(Arc::strong_count(&submitted), 1);
        let completion = ReferenceCompletion::ready(Err("failed while draining".into()));
        let pending = Execution::pending(Ok(submitted.clone()), completion, |error| error.to_string());
        assert_eq!(cancel(pending), Err("failed while draining".to_string()));
        assert_eq!(Arc::strong_count(&submitted), 1);
    }

    #[test]
    fn test_greedy_reference() {
        assert_eq!(greedy_reference(&[-1000.0, 1000.0, 1000.0]).unwrap(), (1, -2.0f64.ln()));
        assert_eq!(greedy_reference(&[0.0]).unwrap(), (0, 0.0));
        for logits in [&[][..], &[1.0, f32::NAN], &[f32::INFINITY]] {
            assert_eq!(
                greedy_reference(logits).unwrap_err().to_string(),
                "expected finite logits over a nonempty vocabulary",
            );
        }
    }

    #[test]
    fn test_greedy_batch_inputs() {
        let rows = [vec![7, 9], vec![7, 8, 4, 3]];
        let batch = GreedyBatch { rows: &rows, lengths: &[1, 3], steps: 3 };
        let (tokens, active, forced) = batch.inputs(1).unwrap();
        assert_eq!(tokens.elements::<i32>().unwrap(), [9, 8]);
        assert_eq!(active.elements::<bool>().unwrap(), [true, true]);
        assert_eq!(forced.elements::<bool>().unwrap(), [true, true]);
        let (tokens, active, forced) = batch.inputs(2).unwrap();
        assert_eq!(tokens.elements::<i32>().unwrap(), [0, 4]);
        assert_eq!(active.elements::<bool>().unwrap(), [true, true]);
        assert_eq!(forced.elements::<bool>().unwrap(), [false, true]);
        let (tokens, active, forced) = batch.inputs(4).unwrap();
        assert_eq!(tokens.elements::<i32>().unwrap(), [0, 0]);
        assert_eq!(active.elements::<bool>().unwrap(), [false, true]);
        assert_eq!(forced.elements::<bool>().unwrap(), [false, false]);
    }

    #[test]
    fn test_greedy_batch_validate() {
        let configuration = test_configuration();
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone());
        let options = CompilationOptions::new(mesh);
        let rows = [vec![7, 9], vec![7, 8, 4, 3]];
        let batch = GreedyBatch { rows: &rows, lengths: &[1, 3], steps: 3 };
        let decoder = Inkling2Decoder::random(&configuration, 0).unwrap();
        let cache = Inkling2Cache::zeros(&configuration, 2, 6).unwrap();
        let (tokens, active) = step_inputs(&rows, batch.lengths, None).unwrap();
        let mut inputs = (decoder, tokens, active, cache)
            .try_map_named_parameters(|path, array| handler.deserialize(path, array))
            .unwrap();
        let ordinary = compile_step(&session, &configuration, &inputs, options.clone(), Variant::Ordinary).unwrap();
        let candidate = compile_greedy(&session, ordinary.clone(), &inputs, options.clone()).unwrap();
        let initial = batch.validate(&session, &handler, &candidate, &ordinary, &inputs).unwrap();
        assert_eq!(initial["computed_lengths"], json!([4, 6]));
        assert_eq!(initial["prediction_download_bytes"], 80);
        assert_eq!(initial["turns"], 6);
        inputs.0 = negate_vocabulary(&session, &configuration, inputs.0, options).unwrap();
        let refreshed = batch.validate(&session, &handler, &candidate, &ordinary, &inputs).unwrap();
        assert_ne!(initial["tokens"], refreshed["tokens"]);
        assert_eq!(inputs.3.lengths().copy_to_host().unwrap().elements::<i32>().unwrap(), [0, 0]);
    }

    #[test]
    fn test_compile_step_quantized() {
        let configuration = test_configuration().with_nvfp4_layer_count(1);
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone());
        let storage = Storage::new(&configuration, 1, 2, true).unwrap();

        // The first layer stores pairs of signed codes and separate maxima. The second stores one narrow float per
        // weight and labels its exponent bytes as unsigned integers. Vary the bytes between rows and experts.
        let decoder = Inkling2Decoder::random(&configuration, 0).unwrap();
        let weights = decoder.named_parameters().collect::<HashMap<_, _>>();
        let mut arrays = Vec::new();
        let specification = Inkling2Decoder::quantized_specification(&configuration).unwrap();
        for (path, leaf) in specification.named_parameters() {
            let r#type = leaf.r#type();
            let count = r#type.element_count().unwrap().unwrap();
            let array = match r#type.data_type() {
                DataType::U8 => {
                    let codes = (0..count).map(|i| (i * 17 + i / 256 + 10) as u8).collect();
                    HostArray::new(r#type.clone(), codes).unwrap()
                }
                DataType::F8E4M3FN => HostArray::new(r#type.clone(), vec![0x20; count]).unwrap(),
                DataType::F8E8M0FNU => {
                    HostArray::new(r#type.clone().with_data_type(DataType::U8), vec![125; count]).unwrap()
                }
                DataType::F32 if !weights.contains_key(&path) => {
                    let name = leaf.name().strip_suffix("_amax").unwrap();
                    arrays.push((format!("{name}_outer_scale_denominator"), HostArray::vector(vec![16f32]).unwrap()));
                    HostArray::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap()
                }
                _ => weights[&path].clone(),
            };
            arrays.push((leaf.name().to_string(), array));
        }
        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &arrays, &BTreeMap::new()).unwrap();
        let checkpoint = SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "memory").unwrap();
        let decoder = Inkling2Importer::new(configuration.clone())
            .import_quantized(&checkpoint, |path, array| storage.upload(&handler, path, array))
            .unwrap();

        // A single cached token uses only its selected experts. The full sequence evaluates the entire stack.
        let rows = [vec![7]];
        let (tokens, active) = step_inputs(&rows, &[0], None).unwrap();
        let cache = Inkling2Cache::zeros(&configuration, 1, 2).unwrap();
        let (tokens, active, cache) = (tokens, active, cache)
            .try_map_named_parameters(|path, array| handler.deserialize(path, array))
            .unwrap();
        let inputs = (decoder, tokens, active, cache);
        let step =
            compile_step(&session, &configuration, &inputs, CompilationOptions::new(mesh), Variant::Ordinary).unwrap();
        let expected = reference(&session, &handler, &configuration, &inputs.0, &rows, &[0]).unwrap();
        let (logits, cache) = step.execute_async(&session, inputs).r#await().unwrap();
        let actual = logits.copy_to_host().unwrap().elements::<f32>().unwrap();
        let errors = comparison(&actual, &expected, configuration.usable_vocabulary_size()).unwrap();
        assert!(errors["max_absolute_error"].as_f64().unwrap() < 1e-4, "{errors}");
        assert_eq!(errors["greedy_matches"], 1);
        assert_eq!(cache.lengths().copy_to_host().unwrap().elements::<i32>().unwrap(), [1]);
    }

    #[test]
    fn test_compare_projections() {
        let mode = ProjectionComparison::All;
        let mut observations = observations(mode);
        observations[2].logits[0] = -0.0;
        let mut report = json!({});
        assert!(compare_projections(mode, &observations, Some(&[0.0, 1.0]), &[0], 2, &mut report).unwrap());
        assert_eq!(report["variants"]["direct_grouped"]["reference_comparison"]["max_absolute_error"], 0.0);
        observations[0].logits[0] = f32::NAN;
        observations[1].prefix.parameters_mut().last().unwrap().storage_bytes_mut()[0] = 1;
        observations[2].logits.reverse();
        observations[2].report["total_ns"] = json!({"p50": 45, "p95": 106});
        let mut report = json!({});
        assert!(!compare_projections(mode, &observations, None, &[0], 2, &mut report).unwrap());
        let variants = &report["variants"];
        assert_eq!(variants["prepared_vocabulary"]["finite"], false);
        assert_eq!(variants["direct_grouped"]["prefix_state_equal"], false);
        assert_eq!(variants["direct_shared"]["ordinary_comparison"]["greedy_matches"], 0);
        assert_eq!(variants["direct_shared"]["timing_screen"]["median_gain_at_least_10_percent"], true);
        assert_eq!(variants["direct_shared"]["timing_screen"]["p95_regression_at_most_5_percent"], false);
        assert_eq!(variants["ordinary"]["valid"], true);
    }

    #[test]
    fn test_compare_projections_gate_up() {
        let mode = ProjectionComparison::GateUp;
        let mut pair = observations(mode);
        let mut report = json!({});
        assert!(compare_projections(mode, &pair, Some(&[1.0, 0.0]), &[0], 2, &mut report).unwrap());
        pair[0].logits[0] = -0.0;
        assert!(!compare_projections(mode, &pair, None, &[0], 2, &mut report).unwrap());
        let comparison = &report["variants"]["direct_shared"]["ordinary_comparison"];
        assert_eq!(comparison["mismatched_logits"], 1);
        assert_eq!(comparison["greedy_matches"], 1);
        assert_eq!(comparison["max_absolute_error"], 0.0);
        assert_eq!(report["variants"]["ordinary"]["valid"], true);
        pair[0].logits[0] = 0.0;
        pair[0].prefix.parameters_mut().last().unwrap().storage_bytes_mut()[0] = 1;
        assert!(!compare_projections(mode, &pair, None, &[0], 2, &mut report).unwrap());
        assert_eq!(report["variants"]["direct_shared"]["prefix_state_equal"], false);
        pair[0].prefix = pair[1].prefix.clone();
        pair[0].next.parameters_mut().last().unwrap().storage_bytes_mut()[0] = 1;
        assert!(!compare_projections(mode, &pair, None, &[0], 2, &mut report).unwrap());
        assert_eq!(report["variants"]["direct_shared"]["ordinary_state_equal"], false);
    }

    #[test]
    fn test_compare_projections_down() {
        let mode = ProjectionComparison::Down;
        let mut rows = observations(mode);
        let mut report = json!({});
        assert!(compare_projections(mode, &rows, None, &[0], 2, &mut report).unwrap());
        for name in ["direct_grouped", "direct_shared", "ordinary"] {
            assert_eq!(report["variants"][name]["ordinary_comparison"]["mismatched_logits"], 0);
        }
        rows[0].logits[0] = -0.0;
        assert!(!compare_projections(mode, &rows, None, &[0], 2, &mut report).unwrap());
        assert_eq!(report["variants"]["direct_grouped"]["ordinary_comparison"]["mismatched_logits"], 1);
        assert_eq!(report["variants"]["direct_shared"]["valid"], true);
        rows[0].logits[0] = 0.0;
        rows[1].report["cancellation_preserved_prefix"] = json!(false);
        assert!(!compare_projections(mode, &rows, None, &[0], 2, &mut report).unwrap());
        assert_eq!(report["variants"]["direct_grouped"]["valid"], true);
        assert_eq!(report["variants"]["direct_shared"]["valid"], false);
    }
}
