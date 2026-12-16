//! Paged attention with one warp per concurrent split. Each warp schedules both page copies before computing
//! the online softmax. The portable benchmark owns the unrolled definition and its page table contract.

use std::fmt::Write;

use ryft_core::{DataType, Typed, bf16, f16};
use ryft_cuda::kernels::cutile::blackwell::{Warps, multiply_half};
use ryft_cuda::kernels::cutile::{Error, PtxKernel, Target};
use ryft_kernels::{KernelSchedule, VerifiedKernel};

use super::portable::fused_paged_decode;

/// Pad each row by one vector so matrix loads read eight distinct bank groups.
const ROW_BYTES: u32 = 128 * 2 + 16;

/// Each shared page holds 16 padded rows. Its corresponding value page follows it immediately.
const PAGE_BYTES: u32 = 16 * ROW_BYTES;

/// Space occupied by a key page and its value page in shared memory.
const PAGE_PAIR_BYTES: u32 = 2 * PAGE_BYTES;

/// Sixteen lanes each publish two softmax statistics and 32 weighted output channels.
const SPLIT_BYTES: u32 = 16 * 34 * 4;

/// All offsets within a page are static. Only the page number depends on device data.
struct Attention {
    /// Key/value heads per row.
    heads: u32,

    /// Physical pages in each head's pool.
    pages: u32,

    /// Pairs of logical pages in each row.
    splits: u32,

    /// Upper bound on the number of concurrent splits.
    stages: u32,

    /// Element type of the query, key and output.
    query: DataType,

    /// Element type of the value pages and rounded weights.
    value: DataType,
}

/// Binds the two-page variant of [`fused_paged_decode`](mod@fused_paged_decode) for a Blackwell target. Queries
/// and keys use a common `F16` or `BF16` type. Values and rounded attention weights independently use either type.
/// Both products accumulate in `F32`. Warp reductions and approximate exponentials can round differently from the
/// portable implementation. The benchmark supplies 16-byte aligned arrays.
///
/// Up to `STAGES` warps process independent splits concurrently. The first two warps then merge in table order.
pub(super) fn paged_attention<const STAGES: usize>(
    kernel: &VerifiedKernel<'_>,
    target: Target,
    schedule: &KernelSchedule,
) -> Result<PtxKernel, Error> {
    let invalid = |message: &str| Error::Invalid { message: message.into() };
    if !(1..=3).contains(&STAGES)
        || schedule.pipeline_stages().is_some_and(|stages| stages.get() != STAGES)
        || schedule.producer_warps().is_some()
        || schedule.buffering_depth().is_some()
        || schedule.maximum_scratch_bytes().is_some()
        || schedule.persistent_workers().is_some()
    {
        return Err(invalid("unsupported Blackwell attention schedule"));
    }

    let parameters = kernel.definition().operation().parameters();
    let [queries, keys, values, table, lengths, _] = parameters else {
        return Err(invalid("expected five attention inputs and one output"));
    };

    // The dense ABI bounds the element count of every array by `i32::MAX`. The physical page index,
    // the flattened table offset and the final step increment therefore fit in `u32`.
    let abi = PtxKernel::abi(kernel, false, 0)?;
    let query = queries.r#type().data_type();
    let value = values.r#type().data_type();
    let definition = match (query, value) {
        (DataType::BF16, DataType::BF16) => fused_paged_decode::definition::<2, bf16, bf16>,
        (DataType::BF16, DataType::F16) => fused_paged_decode::definition::<2, bf16, f16>,
        (DataType::F16, DataType::BF16) => fused_paged_decode::definition::<2, f16, bf16>,
        (DataType::F16, DataType::F16) => fused_paged_decode::definition::<2, f16, f16>,
        _ => return Err(invalid("paged attention requires `BF16` or `F16` query and value elements")),
    };
    let expected = definition(&queries.r#type(), &keys.r#type(), &values.r#type(), &table.r#type(), &lengths.r#type())
        .map_err(|error| invalid(&error.to_string()))?;

    if expected.semantic_key()? != kernel.definition().semantic_key()? {
        return Err(invalid("the verified program differs from the requested paged attention"));
    }

    let pool = keys.r#type().static_dimensions().ok_or_else(|| invalid("expected a static page pool"))?;
    let indices = table.r#type().static_dimensions().ok_or_else(|| invalid("expected a static page table"))?;
    let pipeline = Attention {
        heads: pool[0] as u32,
        pages: pool[1] as u32,
        splits: indices[1] as u32,
        stages: STAGES as u32,
        query,
        value,
    };
    let warps = Warps::compute(pipeline.consumers(), target)?;
    let (code, bytes) = pipeline.source(warps);
    let blocks = kernel
        .definition()
        .operation()
        .grid()
        .parallel_count()
        .and_then(|count| i32::try_from(count).ok())
        .ok_or_else(|| invalid("expected a static attention grid in the signed `i32` launch range"))?;
    let artifact = warps.artifact(abi, code, blocks as u32, bytes)?;

    // SAFETY: The matched program has independent output tiles and full contiguous pages. The warp bounds
    // every indirect read and waits for its copies before consuming or reusing shared storage.
    unsafe { PtxKernel::bind(kernel, artifact) }
}

impl Attention {
    /// Assign a warp to each concurrent split, including a partial final group.
    fn consumers(&self) -> u32 {
        self.stages.min(self.splits)
    }

    /// Each warp loads two key/value pairs into its own shared storage and processes them in table order.
    fn source(&self, warps: Warps) -> (String, u32) {
        let consumers = self.consumers();
        let scratch = consumers * 2 * PAGE_PAIR_BYTES;
        let channels = if consumers == 1 { 16 } else { 8 };
        let mut code = warps
            .entry(&[("queries", 3), ("keys", 4), ("values", 4), ("table", 3), ("lengths", 2), ("output", 3)], &[]);
        writeln!(
            code,
            ".reg .b32 page<2>, origin, head, dst, column, row, segment, position, length;
             .reg .b32 group_id, quad, channel, query_offset, token, key, value, packed;
             .reg .b32 q<16>, k<4>, v<4>, w<2>;
             .reg .b64 metadata, sizes, result, key_pool, value_pool, key_ptr, value_ptr;
             .reg .pred missing, live<4>, duplicate, pad;
             .reg .f32 lo<4>, hi<4>, dot<4>, weight<4>, partial<32>, total<32>;
             .reg .f32 maximum, normalizer, merged, denominator, next, factor, term, sum, scale;
             shr.u32 slot, tid, 5;
             mov.u32 step, slot;
             div.u32 origin, index, {heads};
             mul.lo.u32 origin, origin, {splits};
             rem.u32 head, index, {heads};
             ld.param.u64 metadata, [table];
             ld.param.u64 key_pool, [keys];
             ld.param.u64 value_pool, [values];
             mov.u32 base, panels;
             mad.lo.u32 base, slot, {slot_bytes}, base;
             shr.u32 group_id, lane, 2;
             and.b32 quad, lane, 3;
             shl.b32 channel, quad, 2;
             and.b32 query_offset, group_id, 3;
             mad.lo.u32 query_offset, query_offset, 256, channel;
             mul.wide.u32 offset, index, 1024;
             cvt.u64.u32 address, query_offset;
             add.u64 offset, offset, address;
             ld.param.u64 address, [queries];
             add.u64 address, address, offset;
             ld.param.u64 result, [output];
             add.u64 result, result, offset;
             ld.param.u64 sizes, [lengths];
             mov.f32 merged, 0fFF7FFFFF;
             mov.f32 denominator, 0f00000000;",
            heads = self.heads,
            splits = self.splits,
            slot_bytes = 2 * PAGE_PAIR_BYTES,
        )
        .unwrap();

        for i in 0..16 {
            writeln!(code, "ld.global.b32 q{i}, [address+{}];", 16 * i).unwrap();
        }
        for i in 0..channels {
            writeln!(code, "mov.f32 total{i}, 0f00000000;").unwrap();
        }

        if consumers > 1 {
            writeln!(
                code,
                ".reg .b32 summary, start_summary, remaining;
                 .reg .pred follower;
                 setp.ge.u32 follower, tid, 64;
                 shr.u32 tmp, tid, 4;
                 mul.wide.u32 offset, tmp, 64;
                 add.u64 result, result, offset;
                 mov.u32 summary, panels;
                 mad.lo.u32 start_summary, lane, 4, summary;
                 add.u32 start_summary, start_summary, {scratch};"
            )
            .unwrap();
        }

        // In a partial group, excess warps repeat the last valid read so every warp reaches the barriers.
        // Only the valid summaries participate in the merge.
        let position = if self.splits.is_multiple_of(consumers) {
            "add.u32 position, origin, step;".to_owned()
        } else {
            format!("min.u32 position, step, {}; add.u32 position, origin, position;", self.splits - 1)
        };

        // A lane supplies one row pointer for the four fragments loaded together. Keys alternate eight
        // columns before advancing by eight rows. Transposed values alternate eight rows first.
        writeln!(
            code,
            "shl.b32 segment, lane, 4;
             shr.u32 row, lane, 4;
             mad.lo.u32 dst, row, 16, segment;
             add.u32 dst, dst, base;
             and.b32 row, lane, 7;
             shr.u32 column, lane, 3;
             and.b32 column, column, 1;
             and.b32 tmp, lane, 16;
             shr.u32 tmp, tmp, 1;
             add.u32 row, row, tmp;
             mad.lo.u32 key, row, {ROW_BYTES}, base;
             mad.lo.u32 key, column, 16, key;
             and.b32 row, lane, 15;
             mad.lo.u32 value, row, {ROW_BYTES}, base;
             shr.u32 row, lane, 4;
             mad.lo.u32 value, row, 16, value;
             add.u32 value, value, {PAGE_BYTES};
             SPLIT:
             mov.f32 maximum, 0fFF7FFFFF;
             mov.f32 normalizer, 0f00000000;
             {position}
             mul.wide.u32 offset, position, 4;
             add.u64 address, sizes, offset;
             ld.global.u32 length, [address];
             mul.wide.u32 offset, position, 8;
             add.u64 address, metadata, offset;
             ld.global.v2.u32 {{page0, page1}}, [address];"
        )
        .unwrap();
        for i in 0..32 {
            writeln!(code, "mov.f32 partial{i}, 0f00000000;").unwrap();
        }

        self.load_pages(&mut code);
        for page in 0..2 {
            writeln!(code, "mad.lo.u32 token, quad, 2, {};", page * 16).unwrap();
            for (i, delta) in [0, 1, 8, 9].into_iter().enumerate() {
                writeln!(code, "add.u32 position, token, {delta};\nsetp.lt.u32 live{i}, position, length;").unwrap();
            }
            writeln!(code, "cp.async.wait_group {};\nbar.warp.sync 0xffffffff;", 1 - page).unwrap();
            self.scores(&mut code, page * PAGE_PAIR_BYTES);
            self.weighted_values(&mut code, page * PAGE_PAIR_BYTES);
        }
        self.merge(&mut code, channels);

        if self.splits > consumers {
            // All warps must enter the last group, including the ones whose summaries it discards.
            writeln!(
                code,
                "add.u32 step, step, {consumers};
                 setp.lt.u32 first, step, {};
                 bar.warp.sync 0xffffffff;
                 @first bra SPLIT;",
                self.splits.next_multiple_of(consumers),
            )
            .unwrap();
        }
        writeln!(
            code,
            "setp.ge.u32 duplicate, tid, {};
             @duplicate bra FINISH;
             max.NaN.f32 denominator, denominator, 0f3F800000;",
            if consumers == 1 { 32 } else { 64 },
        )
        .unwrap();
        if consumers == 1 {
            writeln!(code, "setp.ge.u32 duplicate, lane, 16;\n@duplicate add.u64 result, result, 128;").unwrap();
        }
        for i in 0..channels / 2 {
            writeln!(
                code,
                "div.rn.f32 term, total{}, denominator;
                 div.rn.f32 sum, total{}, denominator;
                 cvt.rn.{}x2.f32 packed, sum, term;
                 st.global.b32 [result+{}], packed;",
                2 * i,
                2 * i + 1,
                self.query,
                16 * i,
            )
            .unwrap();
        }
        writeln!(code, "FINISH:\nret;\n}}").unwrap();
        (code, scratch + if consumers > 1 { consumers * SPLIT_BYTES } else { 0 })
    }

    /// Transfer both pairs before consuming the first. Each warp owns its copies and waits independently.
    fn load_pages(&self, code: &mut String) {
        for page in 0..2 {
            // Redirect missing tiles to a valid address and zero-fill their copies, retaining the original score mask.
            writeln!(
                code,
                "setp.ge.u32 missing, page{page}, {pages};
                 @missing mov.u32 page{page}, 0;
                 mad.lo.u32 page{page}, head, {pages}, page{page};
                 mad.lo.u32 tmp, page{page}, 4096, segment;
                 cvt.u64.u32 offset, tmp;
                 add.u64 key_ptr, key_pool, offset;
                 add.u64 value_ptr, value_pool, offset;",
                pages = self.pages,
            )
            .unwrap();

            // Each half warp transfers one row. Ignore both sources for padding so masked values
            // containing NaNs cannot reach a multiply, even when their weights are zero.
            for pair in 0..8 {
                writeln!(
                    code,
                    "add.u32 position, row, {};
                     setp.ge.or.u32 pad, position, length, missing;",
                    page * 16 + pair * 2,
                )
                .unwrap();
                for (pointer, panel) in [("key_ptr", 0), ("value_ptr", PAGE_BYTES)] {
                    writeln!(
                        code,
                        "cp.async.cg.shared.global [dst+{}], [{pointer}+{}], 16, pad;",
                        page * PAGE_PAIR_BYTES + panel + pair * 2 * ROW_BYTES,
                        pair * 512,
                    )
                    .unwrap();
                }
            }
            writeln!(code, "cp.async.commit_group;").unwrap();
        }
    }

    /// Merge contributions in table order, preserving separate rounding of both terms before the sum.
    fn merge(&self, code: &mut String, channels: u32) {
        let consumers = self.consumers();
        if consumers > 1 {
            self.publish(code);
        } else {
            // The matrix instruction computes each query twice. Normalize opposite column halves in parallel.
            writeln!(code, "setp.ge.u32 duplicate, lane, 16;").unwrap();
            for i in 0..16 {
                writeln!(code, "selp.f32 partial{i}, partial{}, partial{i}, duplicate;", i + 16).unwrap();
            }
        }

        writeln!(code, "max.NaN.f32 next, merged, maximum;").unwrap();
        exponential(code, "factor", "merged");
        exponential(code, "scale", "maximum");
        writeln!(
            code,
            "mov.f32 merged, next;
             mul.rn.f32 denominator, denominator, factor;
             mul.rn.f32 term, normalizer, scale;
             add.rn.f32 denominator, denominator, term;"
        )
        .unwrap();
        for i in 0..channels {
            writeln!(
                code,
                "mul.rn.f32 total{i}, total{i}, factor;
                 mul.rn.f32 term, partial{i}, scale;
                 add.rn.f32 total{i}, total{i}, term;"
            )
            .unwrap();
        }
        if consumers > 1 {
            writeln!(
                code,
                "add.u32 summary, summary, {SPLIT_BYTES};
                 sub.u32 remaining, remaining, 1;
                 setp.ne.u32 first, remaining, 0;
                 @first bra MERGE;
                 REUSE:
                 bar.sync 0;"
            )
            .unwrap();
        }
    }

    /// Every warp publishes 32 channels per lane. The first two warps each merge 64 columns in split order.
    /// Synchronize before publishing another set of summaries so a later split cannot overwrite an earlier one.
    fn publish(&self, code: &mut String) {
        writeln!(
            code,
            "setp.ge.u32 duplicate, lane, 16;
             mad.lo.u32 summary, slot, {SPLIT_BYTES}, start_summary;
             @!duplicate st.shared.f32 [summary], maximum;
             @!duplicate st.shared.f32 [summary+64], normalizer;"
        )
        .unwrap();
        for i in 0..32 {
            writeln!(code, "@!duplicate st.shared.f32 [summary+{}], partial{i};", 128 + i * 64).unwrap();
        }

        // All merging warps subtract their slot to recover the first split of this group.
        let consumers = self.consumers();
        let remaining = if self.splits.is_multiple_of(consumers) {
            format!("mov.u32 remaining, {consumers};")
        } else {
            format!(
                "sub.u32 remaining, step, slot;
                 sub.u32 remaining, {}, remaining;
                 min.u32 remaining, remaining, {consumers};",
                self.splits,
            )
        };
        writeln!(
            code,
            "bar.sync 0;
             @follower bra REUSE;
             {remaining}
             mov.u32 summary, start_summary;
             @duplicate sub.u32 summary, summary, 64;
             MERGE:
             ld.shared.f32 maximum, [summary];
             ld.shared.f32 normalizer, [summary+64];
             shr.u32 tmp, tid, 4;
             mad.lo.u32 tmp, tmp, 512, summary;"
        )
        .unwrap();
        for i in 0..8 {
            writeln!(code, "ld.shared.f32 partial{i}, [tmp+{}];", 128 + i * 64).unwrap();
        }
    }

    /// Each lane accumulates two adjacent logits in each half of the page. Keep the denominator in `F32`
    /// even though the value multiplication below consumes rounded half-precision weights.
    fn scores(&self, code: &mut String, page: u32) {
        for slice in 0..8 {
            let a = format!("q{}", 2 * slice);
            let b = format!("q{}", 2 * slice + 1);
            writeln!(
                code,
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{k0, k1, k2, k3}}, [key+{}];",
                page + slice * 32,
            )
            .unwrap();
            multiply_half(code, [&a, &b], ["k0", "k1"], "lo", slice != 0, self.query);
            multiply_half(code, [&a, &b], ["k2", "k3"], "hi", slice != 0, self.query);
        }
        writeln!(code, "mov.f32 next, maximum;").unwrap();
        for (i, score) in ["lo0", "lo1", "hi0", "hi1"].into_iter().enumerate() {
            writeln!(
                code,
                "mul.rn.f32 {score}, {score}, 0f3DB504F3;
                 @!live{i} mov.f32 {score}, 0fFF7FFFFF;
                 max.NaN.f32 next, next, {score};"
            )
            .unwrap();
        }
        for mask in [1, 2] {
            writeln!(
                code,
                "shfl.sync.bfly.b32 term, next, {mask}, 31, 0xffffffff;
                 max.NaN.f32 next, next, term;"
            )
            .unwrap();
        }
        exponential(code, "factor", "maximum");
        writeln!(code, "mov.f32 maximum, next;\nmov.f32 sum, 0f00000000;").unwrap();
        for (i, score) in ["lo0", "lo1", "hi0", "hi1"].into_iter().enumerate() {
            exponential(code, &format!("weight{i}"), score);
            writeln!(code, "add.rn.f32 sum, sum, weight{i};").unwrap();
        }
        for mask in [1, 2] {
            writeln!(
                code,
                "shfl.sync.bfly.b32 term, sum, {mask}, 31, 0xffffffff;
                 add.rn.f32 sum, sum, term;"
            )
            .unwrap();
        }
        writeln!(
            code,
            "mul.rn.f32 normalizer, normalizer, factor;
             add.rn.f32 normalizer, normalizer, sum;"
        )
        .unwrap();
    }

    /// Transpose complete value fragments and multiply two groups of eight channels per matrix load.
    fn weighted_values(&self, code: &mut String, page: u32) {
        for i in 0..2 {
            let even = 2 * i;
            let odd = even + 1;
            writeln!(code, "cvt.rn.{}x2.f32 w{i}, weight{odd}, weight{even};", self.value).unwrap();
        }
        for tile in 0..8 {
            writeln!(
                code,
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{v0, v1, v2, v3}}, [value+{}];",
                page + 32 * tile,
            )
            .unwrap();
            for (half, values) in [["v0", "v1"], ["v2", "v3"]].into_iter().enumerate() {
                multiply_half(code, ["w0", "w1"], values, "dot", false, self.value);
                for i in 0..2 {
                    let j = tile as usize * 4 + half * 2 + i;
                    writeln!(
                        code,
                        "mul.rn.f32 partial{j}, partial{j}, factor;
                         add.rn.f32 partial{j}, partial{j}, dot{i};"
                    )
                    .unwrap();
                }
            }
        }
    }
}

/// Computes exp(value - next) using the device's base-two exponential and log2(e).
fn exponential(code: &mut String, result: &str, value: &str) {
    writeln!(
        code,
        "sub.rn.f32 {result}, {value}, next;
         mul.rn.f32 {result}, {result}, 0f3FB8AA3B;
         ex2.approx.f32 {result}, {result};"
    )
    .unwrap();
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayElement, ArrayType};
    use ryft_kernels::KernelDefinition;
    use ryft_macros::kernel;

    use crate::kernels::cutile::compiler::Compiler;
    use crate::kernels::cutile::{Assembly, CompiledKernel, Options};

    use super::super::{compare, data, device_target};
    use super::*;

    /// Two rows, two key/value heads and variable split count.
    fn definition<Query: ArrayElement, Value: ArrayElement>(splits: usize) -> KernelDefinition {
        let queries = ArrayType::new_static(Query::data_type(), [2, 8, 128]);
        let keys = ArrayType::new_static(Query::data_type(), [2, 4, 16, 128]);
        let values = ArrayType::new_static(Value::data_type(), [2, 4, 16, 128]);
        let table = ArrayType::new_static(DataType::U32, [2, splits, 2]);
        let lengths = ArrayType::new_static(DataType::U32, [2, splits]);
        fused_paged_decode::definition::<2, Query, Value>(&queries, &keys, &values, &table, &lengths).unwrap()
    }

    #[test]
    fn test_paged_attention() {
        let target = Target::new(10, 0).unwrap();
        for (splits, threads, scratch) in [(1, 32, 17_408), (2, 64, 39_168), (3, 64, 39_168), (4, 64, 39_168)] {
            let definition = definition::<bf16, bf16>(splits);
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new();
            let binding = paged_attention::<2>(&kernel, target, &schedule).unwrap();
            let launch = binding.artifact().launch_dimensions();
            assert_eq!(launch.grid(), [4, 1, 1]);
            assert_eq!(launch.block(), [threads, 1, 1]);
            assert_eq!(launch.dynamic_shared_memory_bytes(), scratch);
            let source = std::str::from_utf8(binding.artifact().image()).unwrap();
            assert_eq!(source.matches("cp.async.cg.shared").count(), 32);
            assert_eq!(source.matches("mma.sync.aligned.m16n8k16").count(), 64);
            assert_eq!(source.matches("min.u32 position").count(), usize::from(splits == 3));
            assert_eq!(source.matches("min.u32 remaining").count(), usize::from(splits == 3));
            let options = Options::new().with_ptx(binding);
            Assembly::new(&kernel, None, target, &options, &schedule).unwrap();
            assert!(matches!(
                Assembly::new(&kernel, None, Target::new(9, 0).unwrap(), &options, &schedule),
                Err(Error::Invalid { message })
                    if message == "PTX binding differs from the kernel, target or shard policy",
            ));
        }
    }

    #[test]
    fn test_paged_attention_target() {
        let definition = definition::<bf16, bf16>(2);
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        for (major, minor) in [(10, 0), (12, 0), (12, 1)] {
            let target = Target::new(major, minor).unwrap();
            let binding = paged_attention::<2>(&kernel, target, &schedule).unwrap();
            let source = std::str::from_utf8(binding.artifact().image()).unwrap();
            assert_eq!(source.lines().nth(1).unwrap().trim(), format!(".target {}", target.architecture()));
            assert_eq!(binding.artifact().target_architecture(), target.architecture());
            let options = Options::new().with_ptx(binding);
            Assembly::new(&kernel, None, target, &options, &schedule).unwrap();
        }

        assert!(matches!(
            paged_attention::<2>(&kernel, Target::new(9, 0).unwrap(), &schedule),
            Err(Error::Invalid { message }) if message == "compute warps require `sm_100`, `sm_120` or `sm_121`",
        ));
    }

    #[test]
    #[ignore = "requires the CUDA compiler tools"]
    fn test_paged_attention_compilation() {
        let compiler = Compiler::from_env();
        let schedule = KernelSchedule::new();
        for definition in [
            definition::<bf16, bf16>(3),
            definition::<bf16, f16>(3),
            definition::<f16, bf16>(3),
            definition::<f16, f16>(3),
        ] {
            let kernel = definition.verify().unwrap();
            for (major, minor) in [(10, 0), (12, 0), (12, 1)] {
                let target = Target::new(major, minor).unwrap();
                let binding = paged_attention::<3>(&kernel, target, &schedule).unwrap();
                let options = Options::new().with_ptx(binding.clone());
                let compiled = kernel.compile(&compiler, &target, &options, &schedule).unwrap();
                assert_eq!(compiled.artifact().target_architecture(), target.architecture());
                let cubin = compiled.artifact().bytes().to_vec();
                let restored = CompiledKernel::from_manifest_with_ptx(&kernel, compiled.manifest(), cubin, &binding);
                assert_eq!(restored.unwrap(), compiled);
            }
        }
    }

    #[test]
    fn test_paged_attention_precision() {
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        for (definition, query, value) in [
            (definition::<bf16, bf16>(2), "bf16", "bf16"),
            (definition::<bf16, f16>(2), "bf16", "f16"),
            (definition::<f16, bf16>(2), "f16", "bf16"),
            (definition::<f16, f16>(2), "f16", "f16"),
        ] {
            let kernel = definition.verify().unwrap();
            let binding = paged_attention::<2>(&kernel, target, &schedule).unwrap();
            let source = std::str::from_utf8(binding.artifact().image()).unwrap();
            let first = source.find("mma.sync.").unwrap();
            let last = source.rfind("mma.sync.").unwrap();
            assert!(source[first..].lines().next().unwrap().contains(&format!(".f32.{query}.{query}.f32")));
            assert!(source[first..last].contains(&format!("cvt.rn.{value}x2.f32")));
            assert!(source[last..].lines().next().unwrap().contains(&format!(".f32.{value}.{value}.f32")));
            assert!(source[last..].contains(&format!("cvt.rn.{query}x2.f32")));
        }

        let unsupported = definition::<f32, bf16>(1);
        assert!(matches!(
            paged_attention::<1>(&unsupported.verify().unwrap(), target, &schedule),
            Err(Error::Invalid { message })
                if message == "paged attention requires `BF16` or `F16` query and value elements",
        ));
    }

    #[test]
    fn test_paged_attention_contract() {
        // Same grid, argument order, access modes and output shape as attention. The body only copies the queries.
        #[kernel(crate = "ryft_kernels", grid(row = queries.shape()[0], head = keys.shape()[0]))]
        fn identity(
            #[input(data_type = BF16, rank = 3, block = [1, 4, 128], index = [row, head, 0])] queries: &Array,
            #[input(data_type = BF16, rank = 4)] keys: &Array,
            #[input(data_type = BF16, rank = 4)] values: &Array,
            #[input(data_type = U32, rank = 3)] table: &Array,
            #[input(data_type = U32, rank = 2)] lengths: &Array,
            #[output(
                data_type = BF16, shape = [queries.shape()[0], queries.shape()[1], 128],
                block = [1, 4, 128], index = [row, head, 0],
            )]
            output: &mut Array,
        ) {
            output.store(queries.load());
        }

        let definition = definition::<bf16, bf16>(2);
        let parameters = definition.operation().parameters();
        let input = |index: usize| parameters[index].r#type().into_owned();
        let copy = identity::definition(&input(0), &input(1), &input(2), &input(3), &input(4)).unwrap();
        let kernel = copy.verify().unwrap();

        assert!(matches!(
            paged_attention::<2>(&kernel, Target::new(10, 0).unwrap(), &KernelSchedule::new()),
            Err(Error::Invalid { message })
                if message == "the verified program differs from the requested paged attention",
        ));
    }

    #[test]
    fn test_paged_attention_schedule() {
        let target = Target::new(10, 0).unwrap();
        let definition = definition::<bf16, bf16>(1);
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let two = NonZeroUsize::new(2).unwrap();
        for result in [
            paged_attention::<0>(&kernel, target, &schedule),
            paged_attention::<4>(&kernel, target, &schedule),
            paged_attention::<1>(&kernel, target, &schedule.with_pipeline_stages(two)),
            paged_attention::<1>(&kernel, target, &schedule.with_producer_warps(two)),
            paged_attention::<1>(&kernel, target, &schedule.with_buffering_depth(two)),
            paged_attention::<1>(&kernel, target, &schedule.with_persistent_workers(two)),
            paged_attention::<1>(&kernel, target, &schedule.with_maximum_scratch_bytes(4096)),
        ] {
            assert!(
                matches!(result, Err(Error::Invalid {message}) if message == "unsupported Blackwell attention schedule")
            );
        }
    }

    #[test]
    #[ignore = "requires a supported Blackwell GPU and the CUDA compiler tools"]
    fn test_paged_attention_execution() {
        for splits in [1, 2, 3, 5, 6, 7] {
            check_attention::<bf16, bf16>(splits);
        }
        check_attention::<bf16, f16>(3);
        check_attention::<f16, bf16>(3);
        check_attention::<f16, f16>(3);
    }

    /// Compares a short, two-row request and longer split reductions.
    fn check_attention<Query: ArrayElement, Value: ArrayElement>(splits: usize) {
        println!("attention split count {splits}, query {}, value {}", Query::data_type(), Value::data_type());
        let (rows, heads, pages) = if splits == 1 { (2, 8, 4) } else { (3, 2, 5) };
        let queries = data(&[rows, 4 * heads, 128], 3).converted_to(Query::data_type()).unwrap();
        let pool = |seed| {
            let array = data(&[heads, pages, 16, 128], seed);
            if splits == 1 {
                return array;
            }

            // Page four is used only as a partial page. Its final eleven entries must never reach either dot result.
            let mut values = array.elements::<bf16>().unwrap();
            for head in 0..heads {
                let first = (head * 5 + 4) * 16 * 128;
                values[first + 5 * 128..first + 16 * 128].fill(bf16::NAN);
            }
            Array::from_elements(array.r#type().into_owned(), &values).unwrap()
        };
        let keys = pool(7).converted_to(Query::data_type()).unwrap();
        let values = pool(17).converted_to(Value::data_type()).unwrap();

        let (indices, lengths) = if splits == 1 {
            (vec![0u32, 1, 0, 2], vec![17u32, 32])
        } else {
            let mut indices = Vec::new();
            let mut lengths = Vec::new();
            for row in 0..rows {
                for split in 0..splits {
                    let (pair, length) = match (row, split % 3) {
                        (0, _) => ([4, 4], 0),
                        (1, 0) => ([3, 4], 21),
                        (1, 1) => ([2, 1], 32),
                        (1, _) => ([0, 4], 16),
                        (_, 0) => ([4, 0], 5),
                        (_, 1) => ([3, 2], 17),
                        // Page five lies outside the pool and contributes a zero-padded tile.
                        _ => ([5, 0], 3),
                    };
                    indices.extend(pair);
                    lengths.push(length);
                }
            }
            (indices, lengths)
        };

        let table = Array::from_elements(ArrayType::new_static(DataType::U32, [rows, splits, 2]), &indices).unwrap();
        let lengths = Array::from_elements(ArrayType::new_static(DataType::U32, [rows, splits]), &lengths).unwrap();
        let definition = fused_paged_decode::definition::<2, Query, Value>(
            &queries.r#type(),
            &keys.r#type(),
            &values.r#type(),
            &table.r#type(),
            &lengths.r#type(),
        )
        .unwrap();

        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let target = device_target();
        let bindings = vec![
            (paged_attention::<1>(&kernel, target, &schedule).unwrap(), schedule),
            (paged_attention::<2>(&kernel, target, &schedule).unwrap(), schedule),
            (paged_attention::<3>(&kernel, target, &schedule).unwrap(), schedule),
        ];

        compare(target, definition, vec![queries, keys, values, table, lengths], bindings);
    }
}
