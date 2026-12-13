//! Computes grouped-query attention for one new token per sequence using a paged key/value cache.
//!
//! Each query attends to its sequence's live tokens, computing `softmax(Q Kᵀ / √128) V`. A page table makes each
//! sequence look contiguous even when its pages are scattered in memory. Here is the example that `main` executes.
//!
//! ```text
//! logical token       0 ─────────── 15    16 ── 18
//! table slot                 0                1
//!                            ↓                ↓
//! physical page              2                0
//! live values            16 × 1             3 × 20
//! ```
//!
//! The query is zero, so all 19 scores are equal. Every output channel is `(16 × 1 + 3 × 20) / 19 = 4`.
//! Query heads 12 through 15 share key/value head 3. A single program computes all four, reading each page once.
//!
//! ## How the two kernels fit together
//!
//! `partition` divides each row into consecutive ranges of whole pages, called splits. Only the page numbers
//! and token counts change shape. `paged_decode` computes a partial result for each (row, KV head, split).
//! For a single long sequence, the eight KV heads alone would leave most of the GPU idle. Splitting gives independent
//! programs different parts of that sequence. `merge` combines the partial results, then normalizes once.
//!
//! Each program keeps the same three quantities for each query. If `s` denotes the scores seen so far, they are
//! `m = max(s)`, `z = Σ exp(s − m)` and `u = Σ exp(s − m) V`. The output is `u / z`. Updating these quantities
//! keeps the working set independent of the sequence length and avoids writing the full score matrix to memory.
//!
//! ## Running the example
//!
//! Use the host interpreter alone or run on CUDA with `tileiras` from CUDA 13.3 or newer.
//! The GPU version also needs the matching `ptxas` and `libnvvm`, as in the `cutile_kernel` example.
//! Both computations use kernels written with the [`kernel`] macro.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example paged_decode
//! cargo test -p ryft --no-default-features --example paged_decode
//!
//! export RYFT_CUTILE_TILEIRAS=/path/to/tileiras
//! cargo run --release -p ryft --features cutile,cuda-13 --example paged_decode
//! cargo test --release -p ryft --features cutile,cuda-13 --example paged_decode -- --ignored --test-threads=1
//! ```

use std::error::Error;

use ryft::{
    Add, Array, ArrayType, ConvertElementType, DataType, Dot, DotDimensionNumbers, Exp, Max, Mul, ProgramError, Reduce,
    ReductionKind, Reshape, Sub, Typed, bf16, kernel,
};

/// Streams one group's keys and values through an online softmax. The [`kernel`] macro generates both a host
/// callable and a portable definition that the GPU compiler can specialize to the inputs' shapes.
///
/// # Parameters
///
///   - `queries`: One query per row and head, shaped `[batch, 32, 128]`.
///   - `keys`: Physical pages shaped `[8, pages, tokens per page, 128]`.
///   - `values`: Values with the same shape and page order as `keys`.
///   - `table`: Physical page numbers in logical order, shaped `[batch, splits, slots per split]`.
///   - `lengths`: Number of live tokens in each split, shaped `[batch, splits]`.
///   - `maxima`: Largest logit seen by each query in each split, shaped `[batch, 32, splits]`.
///   - `sums`: Sums of weights relative to `maxima`, shaped `[batch, 32, splits]`.
///   - `partials`: Unnormalized weighted values, shaped `[batch, 32, splits, 128]`.
#[kernel(
    grid(row = queries.shape()[0], head = 8, split = table.shape()[1]),
    requires = queries.shape()[1] == 32 && queries.shape()[2] == 128
        && keys.shape()[0] == 8 && keys.shape()[3] == 128
        && (keys.shape()[2] == 16 || keys.shape()[2] == 32 || keys.shape()[2] == 64)
        && values.shape()[0] == 8 && values.shape()[1] == keys.shape()[1]
        && values.shape()[2] == keys.shape()[2] && values.shape()[3] == 128
        && table.shape()[0] == queries.shape()[0] && lengths.shape()[0] == queries.shape()[0]
        && lengths.shape()[1] == table.shape()[1],
)]
fn paged_decode(
    #[input(data_type = BF16, rank = 3, block = [1, 4, 128], index = [row, head, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 4)] keys: &Array,
    #[input(data_type = BF16, rank = 4)] values: &Array,
    #[input(data_type = U32, rank = 3)] table: &Array,
    #[input(data_type = U32, rank = 2, block = [1, 1], index = [row, split])] lengths: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], 32, table.shape()[1]],
        block = [1, 4, 1],
        index = [row, head, split],
    )]
    maxima: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], 32, table.shape()[1]],
        block = [1, 4, 1],
        index = [row, head, split],
    )]
    sums: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], 32, table.shape()[1], 128],
        block = [1, 4, 1, 128],
        index = [row, head, split, 0],
    )]
    partials: &mut Array,
) {
    let query = queries.load().reshape([4, 128]);
    let length = lengths.load().reshape([]);
    let pages = table.tiles([1, 1, 1]).pad(0);
    let key_pages = keys.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);
    let value_pages = values.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);

    // The lowest finite f32 keeps the rescaling of an entirely empty split well-defined. Its two sums stay zero.
    let mut maximum = full::<f32>([4, 1], -3.4028235e38);
    let mut normalizer = zeros::<f32>([4, 1]);
    let mut weighted = zeros::<f32>([4, 128]);
    let score_scale = 128.0f32.rsqrt();
    let offsets = iota::<u32>(keys.shape()[2]);
    let page_size = scalar::<u32>(keys.shape()[2]);
    for slot in 0..table.shape()[2] {
        let start = (slot as u32) * page_size;
        if start < length {
            // The page number selects a physical tile, not a token offset. All four queries reuse this tile.
            let page = pages.load([row, split, slot as u32]).reshape([]);
            let key = key_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
            let value = value_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);

            // Zeroing a padded key would still give it a softmax weight. Exclude it before taking the maximum
            // and mask padded values too, since multiplying a NaN by a zero weight still gives a NaN.
            let live = offsets + start < length;
            let logits = query.dot::<f32>(key.transpose([1, 0])) * score_scale;
            let scores = select(live.broadcast([4, keys.shape()[2]], [1]), logits, -3.4028235e38);
            let valid_values = select(live.broadcast([keys.shape()[2], 128], [0]), value, 0.0);

            (maximum, normalizer, weighted) =
                online_softmax_update(maximum, normalizer, weighted, scores, valid_values);
        }
    }
    maxima.store(maximum.reshape([1, 4, 1]));
    sums.store(normalizer.reshape([1, 4, 1]));
    partials.store(weighted.reshape([1, 4, 1, 128]));
}

/// Incorporates one masked page into the softmax of four queries. The kernel borrows the old accumulator values
/// and replaces all three together. This function also works on ordinary arrays outside a kernel.
fn online_softmax_update<V>(
    maximum: &V,
    normalizer: &V,
    weighted: &V,
    scores: &V,
    valid_values: &V,
) -> Result<(V, V, V), ProgramError>
where
    V: Max + Reduce + Reshape + Sub + Exp + Mul + ConvertElementType + Dot + Add,
{
    // When the maximum rises, both old sums must use the new scale. This is what makes the update
    // equivalent to a single softmax over every page seen so far.
    let next = maximum.max(&scores.reduce(&[1], ReductionKind::Max)?.reshape([4, 1])?)?;
    let scale = maximum.sub(&next)?.exp()?;
    let weights = scores.sub(&next)?.exp()?;

    // BF16 inputs let both matrix products use tensor cores. Keep their accumulators and the sums in FP32.
    let rescaled = weighted.mul(&scale)?;
    let contribution = weights.convert_element_type(DataType::BF16)?.dot_with_accumulation_type(
        valid_values,
        &DotDimensionNumbers::matmul(),
        DataType::F32,
    )?;
    let weighted = rescaled.add(&contribution)?;
    let normalizer = normalizer.mul(&scale)?.add(&weights.reduce(&[1], ReductionKind::Sum)?.reshape([4, 1])?)?;

    Ok((next, normalizer, weighted))
}

/// Combines independent page ranges for one query. Changing the reference maximum rescales each split's
/// unnormalized weights in exactly the same way as adding another page.
#[kernel(grid(row = maxima.shape()[0], head = 32))]
fn merge(
    #[input(data_type = F32, rank = 3, block = [1, 1, maxima.shape()[2]], index = [row, head, 0])] maxima: &Array,
    #[input(data_type = F32, rank = 3, block = [1, 1, maxima.shape()[2]], index = [row, head, 0])] sums: &Array,
    #[input(data_type = F32, rank = 4, block = [1, 1, maxima.shape()[2], 128], index = [row, head, 0, 0])]
    partials: &Array,
    #[output(data_type = BF16, shape = [maxima.shape()[0], 32, 128], block = [1, 1, 128], index = [row, head, 0])]
    output: &mut Array,
) {
    let maximum = maxima.load().reshape([maxima.shape()[2]]);
    let scale = (maximum - maximum.reduce_max([0])).exp();
    let denominator = (sums.load().reshape([maxima.shape()[2]]) * scale).sum([0]);
    let weighted = partials.load().reshape([maxima.shape()[2], 128]);
    let numerator = (weighted * scale.reshape([maxima.shape()[2], 1])).sum([0]);
    // A nonempty row has at least one weight of one. An empty row has a zero numerator and denominator.
    output.store(((numerator / denominator.max(1.0)) as bf16).reshape([1, 1, 128]));
}

/// Divides the page table into equal-sized ranges. Only metadata is copied. The cache itself stays in place.
/// Rows may end in the middle of a range or page. Only live slots must hold valid physical page numbers.
/// Pass `None` to choose the number of splits for the DGX Spark or specify a count to control the grid directly.
pub(crate) fn partition(
    [queries, keys, values, table, lengths]: &[Array; 5],
    splits: Option<usize>,
) -> Result<[Array; 5], Box<dyn Error>> {
    let pool = keys.r#type().static_dimensions().unwrap();
    let shape = table.r#type().static_dimensions().unwrap();
    let (&[8, pages, page_size, 128], &[batch, slots]) = (pool.as_slice(), shape.as_slice()) else {
        return Err("expected a key pool and a rank-2 page table".into());
    };
    if lengths.r#type().static_dimensions().unwrap() != [batch] {
        return Err("expected one length per page table row".into());
    }
    let lengths = lengths.elements::<u32>()?;
    let splits = splits.unwrap_or_else(|| {
        // On the Spark, aim for four programs per multiprocessor. With 48 multiprocessors and eight KV heads,
        // one full row needs 24 splits. Scale down as more tokens are live across the batch. Rounding to a
        // multiple of three lets even batches fill whole waves of 48 programs.
        let capacity = slots * page_size;
        let tokens = lengths.iter().map(|&length| length as usize).sum::<usize>();
        if tokens == 0 {
            return 1;
        }
        (24 * capacity).div_ceil(tokens).next_multiple_of(3).min(24).min(slots)
    });
    if splits == 0 || splits > slots || !matches!(page_size, 16 | 32 | 64) {
        return Err("invalid split count or page size".into());
    }
    let table = table.elements::<u32>()?;
    let slots_per_split = slots.div_ceil(splits);
    let mut indices = vec![0u32; batch * splits * slots_per_split];
    let mut counts = Vec::with_capacity(batch * splits);
    let tokens_per_split = slots_per_split * page_size;
    for (row, length) in lengths.into_iter().enumerate() {
        let used = (length as usize).div_ceil(page_size);
        if used > slots {
            return Err(format!("length exceeds the cache capacity in row {row}").into());
        }
        if table[row * slots..row * slots + used].iter().any(|&page| page as usize >= pages) {
            return Err(format!("invalid physical page in row {row}").into());
        }
        let start = row * splits * slots_per_split;
        indices[start..start + used].copy_from_slice(&table[row * slots..row * slots + used]);
        for part in 0..splits {
            counts.push((length as usize).saturating_sub(part * tokens_per_split).min(tokens_per_split) as u32);
        }
    }
    let table = Array::from_elements(ArrayType::new_static(DataType::U32, [batch, splits, slots_per_split]), &indices)?;
    let lengths = Array::matrix(batch, splits, counts)?;
    Ok([queries.clone(), keys.clone(), values.clone(), table, lengths])
}

/// Builds the worked example. Unused values contain NaNs to make accidental reads visible.
fn example() -> Result<[Array; 5], Box<dyn Error>> {
    let queries = Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 32, 128]), &[bf16::ZERO; 32 * 128])?;
    let pool = ArrayType::new_static(DataType::BF16, [8, 3, 16, 128]);
    let mut values = vec![bf16::NAN; 8 * 3 * 16 * 128];
    for head in values.chunks_mut(3 * 16 * 128) {
        head[..3 * 128].fill(bf16::from_f32(20.0));
        head[2 * 16 * 128..].fill(bf16::ONE);
    }
    let keys = Array::from_elements(pool.clone(), &vec![bf16::ONE; values.len()])?;
    let values = Array::from_elements(pool, &values)?;
    let table = Array::matrix(1, 2, vec![2u32, 0])?;
    Ok([queries, keys, values, table, Array::vector(vec![19u32])?])
}

/// Interprets both kernels on the host, which is useful for inspecting small inputs without a GPU.
fn host([queries, keys, values, table, lengths]: &[Array; 5]) -> Result<Array, Box<dyn Error>> {
    let (maxima, sums, partials) = paged_decode(queries, keys, values, table, lengths)?;
    Ok(merge(&maxima, &sums, &partials)?)
}

/// Runs the same definition on the host and, with the `cutile` feature, on the GPU.
fn main() -> Result<(), Box<dyn Error>> {
    let inputs = partition(&example()?, None)?;
    let result = host(&inputs)?;
    println!("Head 13, first channel = {} (expected 4)", result.elements::<bf16>()?[13 * 128]);
    #[cfg(feature = "cutile")]
    {
        let actual = cuda::run(&inputs)?;
        assert_eq!(actual, result);
        println!("All GPU outputs match the host interpreter.");
    }
    Ok(())
}

/// Stages paged decode and the final reduction for one GPU using Ryft's cuTile compiler.
#[cfg(feature = "cutile")]
pub(crate) mod cuda {
    use std::error::Error;
    use std::path::PathBuf;

    use ryft::cuda::kernels::cutile::{Compiler, Options as CuTileOptions, Target};
    use ryft::cuda::xla::CuTileCustomCallAdapter;
    use ryft::kernels::KernelSchedule;
    use ryft::pjrt::Value as PjrtValue;
    use ryft::xla::{
        Array as XlaArray, CompilationOptions, FromPjrt, KernelCompilerBinding, Platform, RuntimeExtensions, Session,
        Type, Value, stage_kernel,
    };
    use ryft::{
        Array, CompilationTracer, Device, DeviceMesh, ExecutableFunction, LogicalMesh, MeshAxis, MeshAxisType,
        StagedFunction, Typed,
    };

    use super::{merge, paged_decode};

    /// The two staged kernels share a single executable with five inputs and one output.
    type Decode = ExecutableFunction<Session, Vec<Type>, Vec<Type>>;

    /// Compiles both kernels for the shapes of the partitioned inputs on the first CUDA device.
    pub(crate) fn compile(inputs: &[Array; 5]) -> Result<(Session, Decode), Box<dyn Error>> {
        let client = Platform::Cuda.client(None)?;

        // SAFETY: This session runs only the local cuTile compiler's paged decode program. The example controls its
        // inputs and device context through session teardown and never starts graph capture.
        let provider = unsafe { ryft::cuda::xla::runtime_provider() };
        let extensions = RuntimeExtensions::new().with_provider(provider)?;
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

        // The kernel runs on the first GPU, which the program refers to through a mesh of one device.
        let device = client.addressable_devices()?.into_iter().next().ok_or("no addressable CUDA device")?;
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto)?])?,
            vec![Device::from_pjrt(&device)?],
        )?;

        // Target the GPU that owns the buffers. cuTile compiles for one compute capability.
        let PjrtValue::String(capability) = device.attribute("compute_capability")? else {
            return Err("the device does not report its compute capability".into());
        };
        let (major, minor) = capability.split_once('.').ok_or("malformed compute capability")?;
        let tileiras =
            PathBuf::from(std::env::var_os("RYFT_CUTILE_TILEIRAS").ok_or("`RYFT_CUTILE_TILEIRAS` is not set")?);
        let [queries, keys, values, table, lengths] = inputs;

        // On GB10, eight worker warps reduced the 64-token page case from 300 to 272 µs. For smaller pages the
        // compiler's default was faster. Keep this target-specific choice outside the portable kernel.
        let page_size = keys.r#type().static_dimensions().unwrap()[2];
        let warps = (capability == "12.1" && page_size == 64).then_some(8);
        let binding = KernelCompilerBinding::new(
            Compiler::new(tileiras),
            Target::new(major.parse()?, minor.parse()?)?,
            CuTileOptions::default().with_worker_warps(warps)?,
            KernelSchedule::default(),
            CuTileCustomCallAdapter,
            // Limit on the work of the verifier that checks the kernel before it is compiled.
            65_536,
        )?;

        // Staging records the call with concrete shapes. Lowering compiles the kernel and binds its XLA custom call.
        let definition = paged_decode::definition(
            &queries.r#type(),
            &keys.r#type(),
            &values.r#type(),
            &table.r#type(),
            &lengths.r#type(),
        )?;
        let outputs = definition.operation().output_types();
        let [Type::Array(maxima), Type::Array(sums), Type::Array(partials)] = outputs.as_slice() else {
            return Err("expected three partial attention arrays".into());
        };
        let combine = merge::definition(maxima, sums, partials)?;
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| {
                let parts = stage_kernel(inputs[0].context(), &definition, &inputs)?;
                Ok(stage_kernel(inputs[0].context(), &combine, &parts)?)
            },
            vec![],
            definition.operation().input_types(),
            CompilationOptions::new(mesh).with_kernel_compiler_binding(binding),
        )?;
        let compiled = staged.lower(&session)?.compile(&session)?;
        Ok((session, compiled.into_executable()))
    }

    /// Uploads one input and waits for its device buffer to be ready.
    pub(crate) fn upload(session: &Session, array: &Array) -> Result<Value, Box<dyn Error>> {
        let device = XlaArray::from_host_buffer(
            session,
            array.r#type().into_owned(),
            None,
            None,
            array.storage_bytes().to_vec(),
        )?;
        device.block_until_ready()?;
        Ok(Value::Array(device))
    }

    /// Executes the same two kernels as the host interpreter and copies back the final array.
    pub(super) fn run(inputs: &[Array; 5]) -> Result<Array, Box<dyn Error>> {
        let (session, decode) = compile(inputs)?;
        let inputs = inputs.iter().map(|array| upload(&session, array)).collect::<Result<Vec<_>, _>>()?;
        let outputs = decode.execute(&session, inputs)?;
        let [Value::Array(output)] = outputs.as_slice() else {
            return Err("expected the attention output to be an array".into());
        };
        Ok(output.copy_to_host()?)
    }
}

#[cfg(test)]
mod tests {
    use ryft::TypeError;
    use ryft::kernels::KernelError;

    use super::*;

    /// Builds a shared prefix in logical order and computes the dense reference before scattering it into pages.
    fn mixed_lengths() -> ([Array; 5], Vec<f64>) {
        let lengths = [0u32, 1, 15, 16, 17, 35];
        let batch = lengths.len();
        let sample = |index: usize| bf16::from_f32(((index * 37 % 113) as f32 - 56.0) / 64.0);
        let mut queries = (0..batch * 32 * 128).map(sample).collect::<Vec<_>>();
        let mut keys = (0..8 * 35 * 128).map(|index| sample(index * 7)).collect::<Vec<_>>();
        let values = (0..8 * 35 * 128).map(|index| sample(index * 11)).collect::<Vec<_>>();
        // The last split contains a logit large enough to overflow a naive exponential.
        queries[(batch - 1) * 32 * 128] = bf16::from_f32(64.0);
        keys[34 * 128] = bf16::from_f32(64.0);

        let mut expected = vec![0.0; queries.len()];
        for (row, &length) in lengths.iter().enumerate() {
            for head in 0..32 {
                let start = (row * 32 + head) * 128;
                let query = &queries[start..start + 128];
                let base = (head / 4) * 35 * 128;
                let range = base..base + length as usize * 128;
                let scores = keys[range.clone()]
                    .chunks(128)
                    .map(|key| {
                        let dot = query.iter().zip(key).map(|(q, k)| q.to_f64() * k.to_f64()).sum::<f64>();
                        dot / 128.0f64.sqrt()
                    })
                    .collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights = scores.iter().map(|score| (score - maximum).exp()).collect::<Vec<_>>();
                let sum = weights.iter().sum::<f64>();
                for (weight, value) in weights.iter().zip(values[range].chunks(128)) {
                    for channel in 0..128 {
                        expected[start + channel] += weight / sum * value[channel].to_f64();
                    }
                }
            }
        }

        let pages = [2u32, 0, 1];
        let pack = |logical: &[bf16]| {
            let mut pool = vec![bf16::NAN; 8 * 3 * 16 * 128];
            for (head, tokens) in logical.chunks(35 * 128).enumerate() {
                for (slot, page) in tokens.chunks(16 * 128).enumerate() {
                    let start = (head * 3 + pages[slot] as usize) * 16 * 128;
                    pool[start..start + page.len()].copy_from_slice(page);
                }
            }
            Array::from_elements(ArrayType::new_static(DataType::BF16, [8, 3, 16, 128]), &pool).unwrap()
        };
        let mut table = pages.repeat(batch);
        for (row, &length) in lengths.iter().enumerate() {
            table[row * 3 + length.div_ceil(16) as usize..(row + 1) * 3].fill(u32::MAX);
        }
        let inputs = [
            Array::from_elements(ArrayType::new_static(DataType::BF16, [batch, 32, 128]), &queries).unwrap(),
            pack(&keys),
            pack(&values),
            Array::matrix(batch, 3, table).unwrap(),
            Array::vector(lengths.to_vec()).unwrap(),
        ];
        (partition(&inputs, Some(2)).unwrap(), expected)
    }

    /// Requires an exactly zero empty row and checks every other element against the dense reference.
    fn check_output(output: &Array, expected: &[f64]) {
        let actual = output.elements::<bf16>().unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(actual[..32 * 128].iter().all(|&value| value == bf16::ZERO));
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let error = (actual.to_f64() - expected).abs();
            assert!(error <= 0.008 + 0.015 * expected.abs(), "output {index} is {actual}, expected {expected}");
        }
    }

    #[test]
    fn test_paged_decode() {
        let expected = vec![bf16::from_f32(4.0); 32 * 128];
        // The same two pages can be combined online or by the final reduction.
        for splits in [1, 2] {
            let inputs = partition(&example().unwrap(), Some(splits)).unwrap();
            assert_eq!(host(&inputs).unwrap().elements::<bf16>().unwrap(), expected);
        }
    }

    #[test]
    fn test_paged_decode_mixed_lengths() {
        let (inputs, expected) = mixed_lengths();
        let output = host(&inputs).unwrap();
        check_output(&output, &expected);
    }

    #[test]
    fn test_paged_decode_shape_requirement() {
        let pool = ArrayType::new_static(DataType::BF16, [8, 3, 16, 128]);
        assert_eq!(
            paged_decode::definition(
                &ArrayType::new_static(DataType::BF16, [1, 31, 128]),
                &pool,
                &pool,
                &ArrayType::new_static(DataType::U32, [1, 2, 1]),
                &ArrayType::new_static(DataType::U32, [1, 2]),
            )
            .map(|_| ()),
            Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied"))),
        );
    }

    #[test]
    fn test_online_softmax_update() {
        /// Isolates the original update so the comparison covers the arithmetic and both precision conversions.
        #[kernel]
        fn inline_update(
            #[inout(data_type = F32, rank = 2)] maximum: &mut Array,
            #[inout(data_type = F32, rank = 2)] normalizer: &mut Array,
            #[inout(data_type = F32, rank = 2)] weighted: &mut Array,
            #[input(data_type = F32, rank = 2)] scores: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
        ) {
            let old_maximum = maximum.load();
            let old_normalizer = normalizer.load();
            let old_weighted = weighted.load();
            let logits = scores.load();
            let valid_values = values.load();
            let next = old_maximum.max(logits.reduce_max_keep_dims([1]));
            let scale = (old_maximum - next).exp();
            let weights = (logits - next).exp();
            let numerator = old_weighted * scale + (weights as bf16).dot::<f32>(valid_values);
            let denominator = old_normalizer * scale + weights.sum_keep_dims([1]);
            maximum.store(next);
            normalizer.store(denominator);
            weighted.store(numerator);
        }

        /// Stages the same update with the helper used inside the page loop.
        #[kernel]
        fn helper_update(
            #[inout(data_type = F32, rank = 2)] maximum: &mut Array,
            #[inout(data_type = F32, rank = 2)] normalizer: &mut Array,
            #[inout(data_type = F32, rank = 2)] weighted: &mut Array,
            #[input(data_type = F32, rank = 2)] scores: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
        ) {
            let (next, denominator, numerator) =
                online_softmax_update(maximum.load(), normalizer.load(), weighted.load(), scores.load(), values.load());
            maximum.store(next);
            normalizer.store(denominator);
            weighted.store(numerator);
        }

        let columns = ArrayType::new_static(DataType::F32, [4, 1]);
        let weighted = ArrayType::new_static(DataType::F32, [4, 128]);
        for page_size in [16, 32, 64] {
            let scores = ArrayType::new_static(DataType::F32, [4, page_size]);
            let values = ArrayType::new_static(DataType::BF16, [page_size, 128]);
            let inline = inline_update::definition(&columns, &columns, &weighted, &scores, &values).unwrap();
            let helper = helper_update::definition(&columns, &columns, &weighted, &scores, &values).unwrap();
            inline.verify().unwrap();
            helper.verify().unwrap();
            assert_eq!(helper.semantic_key().unwrap(), inline.semantic_key().unwrap());
        }
    }

    #[test]
    fn test_partition() {
        let mut inputs = example().unwrap();
        let split_lengths = |inputs: &[Array; 5]| partition(inputs, None).unwrap()[4].elements::<u32>().unwrap();
        assert_eq!(split_lengths(&inputs), [16, 3]);

        // One full row can use all 24 splits when there are enough pages.
        inputs[3] = Array::matrix(1, 48, vec![0u32; 48]).unwrap();
        inputs[4] = Array::vector(vec![768u32]).unwrap();
        assert_eq!(split_lengths(&inputs), [32; 24]);
        inputs[4] = Array::vector(vec![0u32]).unwrap();
        assert_eq!(split_lengths(&inputs), [0]);
    }

    #[test]
    fn test_partition_invalid_metadata() {
        let mut inputs = example().unwrap();
        assert_eq!(partition(&inputs, Some(0)).unwrap_err().to_string(), "invalid split count or page size");
        inputs[4] = Array::vector(vec![1u32, 2]).unwrap();
        assert_eq!(partition(&inputs, Some(1)).unwrap_err().to_string(), "expected one length per page table row");
        inputs[4] = Array::vector(vec![33u32]).unwrap();
        assert_eq!(partition(&inputs, Some(1)).unwrap_err().to_string(), "length exceeds the cache capacity in row 0");
        inputs[4] = Array::vector(vec![19u32]).unwrap();
        inputs[3] = Array::matrix(1, 2, vec![2u32, 3]).unwrap();
        assert_eq!(partition(&inputs, Some(1)).unwrap_err().to_string(), "invalid physical page in row 0");
    }

    #[cfg(feature = "cutile")]
    #[test]
    #[ignore = "requires a CUDA device, the CUDA PJRT plugin and RYFT_CUTILE_TILEIRAS"]
    fn test_paged_decode_cuda() -> Result<(), Box<dyn Error>> {
        let inputs = partition(&example()?, None)?;
        assert_eq!(cuda::run(&inputs)?, host(&inputs)?);
        let (inputs, expected) = mixed_lengths();
        check_output(&cuda::run(&inputs)?, &expected);
        Ok(())
    }
}
