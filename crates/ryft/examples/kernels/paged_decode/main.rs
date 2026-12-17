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
//! ## How the Two Kernels Fit Together
//!
//! `partition` divides each row into consecutive ranges of whole pages, called splits. Only the page numbers and
//! token counts change shape. `paged_decode` computes a partial result for each (row, KV head, split).
//! For a single long sequence, the eight KV heads alone would leave most of the GPU idle. Splitting gives independent
//! programs different parts of that sequence. `merge` combines the partial results, then normalizes once.
//!
//! Each program keeps the same three quantities for each query. If `s` denotes the scores seen so far, they are
//! `m = max(s)`, `z = Σ exp(s − m)` and `u = Σ exp(s − m) V`. The output is `u / z`. Updating these quantities
//! keeps the working set independent of the sequence length and avoids writing the full score matrix to memory.
//!
//! Pass `--fused` to keep one worker per row and KV head for all splits. It reads the same page table,
//! runs a bounded page loop for each split and merges the split contributions locally. It writes only the
//! final output. This saves the intermediate arrays and merge launch, but leaves fewer programs to run at once.
//!
//! ## Running the Example
//!
//! Use the host interpreter alone or run on CUDA with `tileiras` from CUDA 13.3 or newer.
//! The GPU version also needs the matching `ptxas` and `libnvvm`, as in the `kernels_cutile` example.
//! Both implementations use the [`ryft::kernel`] macro.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_paged_decode
//! cargo test -p ryft --no-default-features --example kernels_paged_decode
//!
//! export RYFT_CUTILE_TILEIRAS=/path/to/tileiras
//! cargo run --release -p ryft --features cutile,cuda-13 --example kernels_paged_decode
//! cargo run --release -p ryft --features cutile,cuda-13 --example kernels_paged_decode -- --fused
//! cargo test --release -p ryft --features cutile,cuda-13 --example kernels_paged_decode -- --ignored --test-threads=1
//! ```

use std::error::Error;

use ryft::{Array, ArrayType, DataType, Typed, bf16};

use self::kernels::{fused_paged_decode, merge, paged_decode};

mod kernels;

/// Divides the page table into equal-sized ranges. Only metadata is copied. The cache itself stays in place.
/// Rows may end in the middle of a range or page. Only live slots must hold valid physical page numbers.
/// Pass `None` to choose the number of splits for the DGX Spark or specify a count to control the grid directly.
fn partition(
    [queries, keys, values, table, lengths]: &[Array; 5],
    splits: Option<usize>,
) -> Result<[Array; 5], Box<dyn Error>> {
    let pool = keys.r#type().static_dimensions().unwrap();
    let shape = table.r#type().static_dimensions().unwrap();
    let (&[groups, pages, page_size, 128], &[batch, slots]) = (pool.as_slice(), shape.as_slice()) else {
        return Err("expected a key pool and a rank-2 page table".into());
    };
    if groups == 0 {
        return Err("expected at least one key/value head".into());
    }
    if slots == 0 || splits.is_some_and(|count| count == 0 || count > slots) || !matches!(page_size, 16 | 32 | 64) {
        return Err("invalid split count or page size".into());
    }
    if lengths.r#type().static_dimensions().unwrap() != [batch] {
        return Err("expected one length per page table row".into());
    }
    let lengths = lengths.elements::<u32>()?;
    let splits = splits.unwrap_or_else(|| {
        // Aim for four programs per multiprocessor on the 48-SM Spark. Each split supplies one program per
        // key/value head. For the example's eight heads this gives 24 splits for a single full row. Round up
        // to a multiple of three so that even batches at that geometry can fill whole waves of 48 programs.
        let tokens = lengths.iter().map(|&length| length as usize).sum::<usize>();
        if tokens == 0 {
            return 1;
        }
        let target = 192usize.div_ceil(groups);
        (target * slots * page_size).div_ceil(tokens).next_multiple_of(3).min(target).min(slots)
    });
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

        // Each split has the same capacity so the kernel can use one static shape for every row. The counts mark
        // the live tokens, including a partial last page or an entirely empty split.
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

/// Interprets the selected implementation on the host.
fn host([queries, keys, values, table, lengths]: &[Array; 5], fused: bool) -> Result<Array, Box<dyn Error>> {
    if fused {
        return Ok(fused_paged_decode(queries, keys, values, table, lengths)?);
    }
    let (maxima, sums, partials) = paged_decode::<0, _>(queries, keys, values, table, lengths)?;
    Ok(merge(&maxima, &sums, &partials)?)
}

/// Runs the same definition on the host and, with the `cutile` feature, on the GPU.
fn main() -> Result<(), Box<dyn Error>> {
    let fused = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--fused" => true,
        _ => return Err("usage: kernels_paged_decode [--fused]".into()),
    };

    // The logical sequence reads page 2 and then page 0. Partitioning changes the table and counts while both
    // implementations continue to read the same physical key and value arrays.
    let inputs = partition(&example()?, None)?;
    let result = host(&inputs, fused)?;
    let channel = result.elements::<bf16>()?[13 * 128];
    assert_eq!(channel, bf16::from_f32(4.0));
    println!("Head 13, first channel = {channel} (expected 4)");

    #[cfg(feature = "cutile")]
    {
        let actual = cuda::run(&inputs, fused)?;
        assert_eq!(actual, result);
        println!("All GPU outputs match the host interpreter.");
    }
    Ok(())
}

/// Stages paged decode and the final reduction for one GPU using Ryft's cuTile compiler.
#[cfg(feature = "cutile")]
mod cuda {
    use std::error::Error;
    use std::path::PathBuf;

    use ryft::cuda::kernels::cutile::{Compiler, Options as CuTileOptions, Target};
    use ryft::cuda::xla::CuTileCustomCallAdapter;
    use ryft::kernels::{KernelCallContext, KernelSchedule};
    use ryft::pjrt::Value as PjrtValue;
    use ryft::xla::{
        CompilationOptions, FromPjrt, KernelCompilerBinding, PlacementOptions, Platform, Session, Type, Value,
    };
    use ryft::{Array, CompilationTracer, Device, DeviceMesh, ExecutableFunction, LogicalMesh, StagedFunction, Typed};

    use super::{fused_paged_decode, merge, paged_decode};

    /// Both implementations have five inputs and return only the final attention output.
    type Decode = ExecutableFunction<Session, Vec<Type>, Vec<Type>>;

    /// Compiles the selected implementation for the shapes of the partitioned inputs on the first CUDA device.
    fn compile(inputs: &[Array; 5], fused: bool) -> Result<(Session, Decode), Box<dyn Error>> {
        let client = Platform::Cuda.client(None)?;
        let session = Session::builder().client(client).build()?;

        // The kernel runs on the first GPU, which the program refers to through a mesh of one device.
        let device = client.addressable_devices()?.into_iter().next().ok_or("no addressable CUDA device")?;
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&device)?])?;

        // Target the GPU that owns the buffers. cuTile compiles for one compute capability.
        let PjrtValue::String(capability) = device.attribute("compute_capability")? else {
            return Err("the device does not report its compute capability".into());
        };
        let (major, minor) = capability.split_once('.').ok_or("malformed compute capability")?;
        let tileiras =
            PathBuf::from(std::env::var_os("RYFT_CUTILE_TILEIRAS").ok_or("`RYFT_CUTILE_TILEIRAS` is not set")?);
        let [queries, keys, values, table, lengths] = inputs;

        // On GB10, eight worker warps reduced the eight-group, 64-token page case from 300 to 272 µs. For
        // smaller pages the compiler's default was faster. Keep this choice specific to the measured geometry.
        let shape = keys.r#type().static_dimensions().unwrap();
        let warps = (!fused && capability == "12.1" && matches!(shape.as_slice(), [8, _, 64, 128])).then_some(8);
        let binding = KernelCompilerBinding::new(
            Compiler::new(tileiras),
            Target::new(major.parse()?, minor.parse()?)?,
            CuTileOptions::default().with_worker_warps(warps)?,
            KernelSchedule::default(),
            CuTileCustomCallAdapter,
            // Limit on the work of the verifier that checks the kernel before it is compiled.
            65_536,
        )?;

        // Specialize the definition for the input shapes, including the split count and the page size.
        let define = if fused { fused_paged_decode::definition } else { paged_decode::definition::<0> };
        let definition =
            define(&queries.r#type(), &keys.r#type(), &values.r#type(), &table.r#type(), &lengths.r#type())?;

        // Only the split implementation returns intermediate arrays. Specialize the merge using their actual
        // types so changes to the number of splits propagate to the second call.
        let combine = if fused {
            None
        } else {
            let outputs = definition.operation().output_types();
            let [Type::Array(maxima), Type::Array(sums), Type::Array(partials)] = outputs.as_slice() else {
                return Err("expected three partial attention arrays".into());
            };
            Some(merge::definition(maxima, sums, partials)?)
        };

        // Stage the entire computation as one program. Even when there are two calls, the intermediate maxima,
        // sums, and weighted values stay on the device because only the normalized output leaves the program.
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| {
                let context = inputs[0].context();
                let outputs = context.call_kernel(&definition, &inputs)?;
                match &combine {
                    Some(combine) => Ok(context.call_kernel(combine, &outputs)?),
                    None => Ok(outputs),
                }
            },
            vec![],
            definition.operation().input_types(),
            CompilationOptions::new(mesh).with_kernel_compiler_binding(binding),
        )?;

        // Lowering turns each kernel into an XLA custom call. Compiling the enclosing program connects the calls.
        let compiled = staged.lower(&session)?.compile(&session)?;
        Ok((session, compiled.into_executable()))
    }

    /// Executes the selected implementation and copies back the final array.
    pub(super) fn run(inputs: &[Array; 5], fused: bool) -> Result<Array, Box<dyn Error>> {
        let (session, decode) = compile(inputs, fused)?;

        // Place all five inputs together. Execution depends on their transfers, so the host only needs to
        // wait when it reads the final result.
        let inputs = session.place(inputs.clone(), PlacementOptions::default())?;
        let inputs = inputs.into_iter().map(Value::Array).collect();
        let outputs = decode.execute(&session, inputs)?;
        let [Value::Array(output)] = outputs.as_slice() else {
            return Err("expected the attention output to be an array".into());
        };
        Ok(output.copy_to_host()?)
    }
}

#[cfg(test)]
mod tests {
    use ryft::kernels::KernelError;
    use ryft::{TypeError, kernel};

    use super::kernels::{PROJECTION_TILE, merge_projection, online_softmax_update, projected_paged_decode};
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
            for fused in [false, true] {
                assert_eq!(host(&inputs, fused).unwrap().elements::<bf16>().unwrap(), expected);
            }
        }
    }

    #[test]
    fn test_paged_decode_head_groups() {
        // Each group has a single physical page with a distinct constant value. Repeating the page in every
        // slot should preserve that value for all four query heads, regardless of how the slots are split.
        for groups in [1, 2, 3] {
            let query = ArrayType::new_static(DataType::BF16, [1, 4 * groups, 128]);
            let pool = ArrayType::new_static(DataType::BF16, [groups, 1, 16, 128]);
            let values = |size| {
                (1..=groups)
                    .flat_map(|group| std::iter::repeat_n(bf16::from_f32(group as f32), size))
                    .collect::<Vec<_>>()
            };
            let inputs = [
                Array::from_elements(query.clone(), &vec![bf16::ZERO; groups * 4 * 128]).unwrap(),
                Array::from_elements(pool.clone(), &vec![bf16::ZERO; groups * 16 * 128]).unwrap(),
                Array::from_elements(pool, &values(16 * 128)).unwrap(),
                Array::matrix(1, 4, vec![0u32; 4]).unwrap(),
                Array::vector(vec![63u32]).unwrap(),
            ];
            let expected = Array::from_elements(query, &values(4 * 128)).unwrap();
            for splits in 1..=4 {
                let partitioned = partition(&inputs, Some(splits)).unwrap();
                assert_eq!(host(&partitioned, false).unwrap(), expected);
                assert_eq!(host(&partitioned, true).unwrap(), expected);
            }
        }
    }

    #[test]
    fn test_fused_paged_decode_three_splits() {
        // Zero queries give each token equal weight. The three splits contribute 16 × 1, 16 × 3 and 8 × 12.
        let mut inputs = example().unwrap();
        let mut values = vec![bf16::NAN; 8 * 3 * 16 * 128];
        for head in values.chunks_mut(3 * 16 * 128) {
            head[..16 * 128].fill(bf16::from_f32(3.0));
            head[16 * 128..24 * 128].fill(bf16::from_f32(12.0));
            head[32 * 128..].fill(bf16::ONE);
        }
        inputs[2] = Array::from_elements(inputs[2].r#type().into_owned(), &values).unwrap();
        inputs[3] = Array::matrix(1, 3, vec![2u32, 0, 1]).unwrap();
        inputs[4] = Array::vector(vec![40u32]).unwrap();
        let inputs = partition(&inputs, Some(3)).unwrap();
        let actual = host(&inputs, true).unwrap();
        assert_eq!(actual.elements::<bf16>().unwrap(), vec![bf16::from_f32(4.0); 32 * 128]);
        assert_eq!(actual, host(&inputs, false).unwrap());
    }

    #[test]
    fn test_paged_decode_mixed_lengths() {
        let (inputs, expected) = mixed_lengths();
        let output = host(&inputs, false).unwrap();
        check_output(&host(&inputs, true).unwrap(), &expected);
        check_output(&output, &expected);
        let [queries, keys, values, table, lengths] = &inputs;
        let (maxima, sums, partials) = paged_decode::<1, _>(queries, keys, values, table, lengths).unwrap();
        assert_eq!(merge(&maxima, &sums, &partials).unwrap(), output);
    }

    #[test]
    fn test_paged_decode_shape_requirement() {
        let pool = ArrayType::new_static(DataType::BF16, [8, 3, 16, 128]);
        let table = ArrayType::new_static(DataType::U32, [1, 2, 1]);
        let lengths = ArrayType::new_static(DataType::U32, [1, 2]);
        let expected = Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied")));
        for define in [paged_decode::definition::<0>, paged_decode::definition::<1>, fused_paged_decode::definition] {
            let query = ArrayType::new_static(DataType::BF16, [1, 31, 128]);
            assert_eq!(define(&query, &pool, &pool, &table, &lengths).map(|_| ()), expected);
            let query = ArrayType::new_static(DataType::BF16, [1, 32, 128]);
            let values = ArrayType::new_static(DataType::BF16, [7, 3, 16, 128]);
            assert_eq!(define(&query, &pool, &values, &table, &lengths).map(|_| ()), expected);
        }
    }

    #[test]
    fn test_paged_decode_token_offsets() {
        let query = ArrayType::new_static(DataType::BF16, [1, 32, 128]);
        let pool = ArrayType::new_static(DataType::BF16, [8, 3, 64, 128]);
        let lengths = ArrayType::new_static(DataType::U32, [1, 1]);
        let table = |slots| ArrayType::new_static(DataType::U32, [1, 1, slots]);

        // Check the metadata alone. The final page would wrap around to token zero with `U32` arithmetic.
        let oversized = table(u32::MAX as usize / 64 + 2);
        let expected = Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied")));
        assert_eq!(paged_decode::definition::<0>(&query, &pool, &pool, &oversized, &lengths).map(|_| ()), expected);
        assert_eq!(paged_decode::definition::<1>(&query, &pool, &pool, &oversized, &lengths).map(|_| ()), expected);
        assert_eq!(fused_paged_decode::definition(&query, &pool, &pool, &oversized, &lengths).map(|_| ()), expected);

        // An empty page table must not try to build a runtime loop with a bound of zero.
        let empty = paged_decode::definition::<1>(&query, &pool, &pool, &table(0), &lengths).unwrap();
        empty.verify().unwrap();
        fused_paged_decode::definition(&query, &pool, &pool, &table(0), &lengths).unwrap().verify().unwrap();
    }

    #[test]
    fn test_projected_paged_decode() {
        // Row zero has no live pages. The second row has one full page and three tokens in a second split.
        // The first head has uniform weights and the others select the second page with increasing emphasis.
        let hidden = PROJECTION_TILE + 1;
        for groups in [1, 2] {
            let width = groups * 512;
            let mut queries = vec![bf16::ZERO; 2 * width];
            for (index, head) in queries[width..].chunks_mut(128).enumerate() {
                head[0] = bf16::from_f32((index % 4) as f32);
            }
            let pool = ArrayType::new_static(DataType::BF16, [groups, 2, 16, 128]);
            let mut keys = vec![bf16::NAN; groups * 32 * 128];
            let mut values = keys.clone();
            for group in 0..groups {
                for token in 0..19 {
                    let start = (group * 32 + token) * 128;
                    keys[start..start + 128].fill(bf16::ZERO);
                    keys[start] = if token < 16 { bf16::ZERO } else { bf16::from_f32(16.0) };
                    for channel in 0..128 {
                        let value = group + 1 + channel % 7 + usize::from(token >= 16);
                        values[start + channel] = bf16::from_f32(value as f32);
                    }
                }
            }
            let inputs = [
                Array::from_elements(ArrayType::new_static(DataType::BF16, [2, 4 * groups, 128]), &queries).unwrap(),
                Array::from_elements(pool.clone(), &keys).unwrap(),
                Array::from_elements(pool, &values).unwrap(),
                Array::matrix(2, 2, vec![u32::MAX, u32::MAX, 0, 1]).unwrap(),
                Array::vector(vec![0u32, 19]).unwrap(),
            ];
            let inputs = partition(&inputs, Some(2)).unwrap();
            let context = host(&inputs, true).unwrap().elements::<bf16>().unwrap();

            // A sparse, non-square projection checks the order of groups, heads and channels independently.
            let mut weights = vec![bf16::ZERO; hidden * width];
            let mut expected = vec![0.0f32; 2 * groups * hidden];
            let mut output = vec![bf16::ZERO; 2 * hidden];
            for column in 0..hidden {
                let mut sum = 0.0;
                for group in 0..groups {
                    let input = group * 512 + (column % 4) * 128 + column;
                    let coefficient = if group == 0 { 1.125 } else { -0.75 };
                    weights[column * width + input] = bf16::from_f32(coefficient);
                    let contribution = context[width + input].to_f32() * coefficient;
                    expected[(groups + group) * hidden + column] = contribution;
                    sum += contribution;
                }
                output[hidden + column] = bf16::from_f32(sum);
            }
            let weights = Array::matrix(hidden, width, weights).unwrap();
            let [queries, keys, values, table, lengths] = &inputs;
            let partials = projected_paged_decode(queries, keys, values, table, lengths, &weights).unwrap();

            // The first contribution distinguishes rounding the context from projecting an unrounded average.
            assert_eq!(expected[groups * hidden], bf16::from_f32(22.0 / 19.0).to_f32() * 1.125);
            assert_eq!(partials.elements::<f32>().unwrap(), expected);
            assert_eq!(merge_projection(&partials).unwrap(), Array::matrix(2, hidden, output).unwrap());
        }
    }

    #[test]
    fn test_projected_paged_decode_shape_requirement() {
        let queries = ArrayType::new_static(DataType::BF16, [1, 8, 128]);
        let pool = ArrayType::new_static(DataType::BF16, [2, 1, 16, 128]);
        let table = ArrayType::new_static(DataType::U32, [1, 2, 1]);
        let lengths = ArrayType::new_static(DataType::U32, [1, 2]);
        let expected = Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied")));
        for shape in [[1024, 17], [17, 512], [0, 1024]] {
            let weights = ArrayType::new_static(DataType::BF16, shape);
            let definition = projected_paged_decode::definition(&queries, &pool, &pool, &table, &lengths, &weights);
            assert_eq!(definition.map(|_| ()), expected);
        }

        // The second weight tile coordinate is the `U32` query head index, including the head within its group.
        let groups = u32::MAX as usize / 4 + 2;
        let queries = ArrayType::new_static(DataType::BF16, [1, 4 * groups, 128]);
        let pool = ArrayType::new_static(DataType::BF16, [groups, 1, 16, 128]);
        let weights = ArrayType::new_static(DataType::BF16, [1, 512 * groups]);
        let definition = projected_paged_decode::definition(&queries, &pool, &pool, &table, &lengths, &weights);
        assert_eq!(definition.map(|_| ()), expected);
    }

    #[test]
    fn test_merge_projection() {
        // Prematurely rounding each group to `BF16` would give zero after cancellation.
        let shape = ArrayType::new_static(DataType::F32, [1, 2, 1]);
        let partials = Array::from_elements(shape, &[1.001f32, -1.0]).unwrap();
        let output = Array::matrix(1, 1, vec![bf16::from_f32(1.001f32 - 1.0)]).unwrap();
        assert_eq!(merge_projection(&partials).unwrap(), output);
        for shape in [[1, 0, 1], [1, 1, 0]] {
            let partials = ArrayType::new_static(DataType::F32, shape);
            assert_eq!(
                merge_projection::definition(&partials).map(|_| ()),
                Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied"))),
            );
        }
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
    fn test_merge_shape_requirement() {
        let maxima = ArrayType::new_static(DataType::F32, [1, 8, 3]);
        let sums = ArrayType::new_static(DataType::F32, [1, 12, 3]);
        let partials = ArrayType::new_static(DataType::F32, [1, 8, 3, 128]);
        let expected = Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied")));
        assert_eq!(merge::definition(&maxima, &sums, &partials).map(|_| ()), expected);
        assert_eq!(merge::definition(&sums, &sums, &partials).map(|_| ()), expected);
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

        // Halving the number of groups doubles the target split count.
        let smaller_pool = ArrayType::new_static(DataType::BF16, [4, 1, 16, 128]);
        inputs[0] =
            Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 16, 128]), &[bf16::ZERO; 2048]).unwrap();
        inputs[1] = Array::from_elements(smaller_pool, &[bf16::ZERO; 4 * 16 * 128]).unwrap();
        inputs[2] = inputs[1].clone();
        assert_eq!(split_lengths(&inputs), [16; 48]);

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

        inputs[1] =
            Array::from_elements(ArrayType::new_static(DataType::BF16, [0, 1, 16, 128]), &[] as &[bf16]).unwrap();
        assert_eq!(partition(&inputs, None).unwrap_err().to_string(), "expected at least one key/value head");
    }

    #[cfg(feature = "cutile")]
    #[test]
    #[ignore = "requires a CUDA device, the CUDA PJRT plugin and RYFT_CUTILE_TILEIRAS"]
    fn test_paged_decode_cuda() -> Result<(), Box<dyn Error>> {
        let inputs = partition(&example()?, None)?;
        let (mixed, expected) = mixed_lengths();
        for fused in [false, true] {
            assert_eq!(cuda::run(&inputs, fused)?, host(&inputs, fused)?);
            check_output(&cuda::run(&mixed, fused)?, &expected);
        }
        Ok(())
    }
}
