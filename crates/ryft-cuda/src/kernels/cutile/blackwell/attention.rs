//! Paged attention with a warp copying pairs of key and value pages and warps computing the online softmax.
//! The page table is dynamic. Each split visits two entries, including fully masked pages.

use std::fmt::Write;

use ryft_core::Typed;
use ryft_kernels::{KernelSchedule, VerifiedKernel};
use ryft_macros::kernel;

use crate::kernels::cutile::blackwell::pipeline::{Ring, Transfer, Warps, advance, multiply_half, release, wait};
use crate::kernels::cutile::ptx::PtxKernel;
use crate::kernels::cutile::{Error, launch_grid};

/// Portable definition for [`PtxKernel::paged_attention`]. Each row has four queries per key/value head and
/// each split has two 16-token pages. The page table indexes the second dimension of the key and value pools.
/// Lengths count valid tokens within each split. Empty splits and padded tokens contribute zero to the output.
#[kernel(
    crate = "ryft_kernels",
    grid(row = queries.shape()[0], head = keys.shape()[0]),
    requires = queries.shape()[1] == 4 * keys.shape()[0] && queries.shape()[2] == 128
        && keys.shape()[0] > 0 && keys.shape()[3] == 128
        && keys.shape()[2] == 16
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && values.shape()[2] == keys.shape()[2] && values.shape()[3] == 128
        && table.shape()[0] == queries.shape()[0] && lengths.shape()[0] == queries.shape()[0]
        && lengths.shape()[1] == table.shape()[1] && table.shape()[1] > 0 && table.shape()[2] == 2,
)]
pub fn paged_attention(
    #[input(data_type = BF16, rank = 3, block = [1, 4, 128], index = [row, head, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 4)] keys: &Array,
    #[input(data_type = BF16, rank = 4)] values: &Array,
    #[input(data_type = U32, rank = 3)] table: &Array,
    #[input(data_type = U32, rank = 2)] lengths: &Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1], 128],
        block = [1, 4, 128],
        index = [row, head, 0],
    )]
    output: &mut Array,
) {
    let query = queries.load().reshape([4, 128]);
    let split_lengths = lengths.tiles([1, 1]).pad(0);
    let pages = table.tiles([1, 1, 1]).pad(0);
    let key_pages = keys.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);
    let value_pages = values.tiles([1, 1, keys.shape()[2], 128]).pad(0.0);

    let mut merged_maximum = full::<f32>([4, 1], -3.4028235e38);
    let mut merged_normalizer = zeros::<f32>([4, 1]);
    let mut merged_weighted = zeros::<f32>([4, 128]);

    for part in 0..table.shape()[1] {
        let split = part as u32;
        let length = split_lengths.load([row, split]).reshape([]);
        let mut maximum = full::<f32>([4, 1], -3.4028235e38);
        let mut normalizer = zeros::<f32>([4, 1]);
        let mut weighted = zeros::<f32>([4, 128]);
        let score_scale = 128.0f32.rsqrt();
        let page_size = scalar::<u32>(keys.shape()[2]);

        #[unroll]
        for index in 0..2 {
            let slot = scalar::<u32>(index);
            let start = slot * page_size;
            let page = pages.load([row, split, slot]).reshape([]);
            let key = key_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
            let value = value_pages.load([head, page, 0u32, 0u32]).reshape([keys.shape()[2], 128]);
            let live = iota::<u32>(keys.shape()[2]) + start < length;
            let logits = query.dot::<f32>(key.transpose([1, 0])) * score_scale;
            let scores = select(live.broadcast([4, 16], [1]), logits, -3.4028235e38);
            let valid = select(live.broadcast([16, 128], [0]), value, 0.0);
            let next = maximum.max(scores.reduce_max([1]).reshape([4, 1]));
            let scale = (maximum - next).exp();
            let weights = (scores - next).exp();
            weighted = weighted * scale + (weights as bf16).dot::<f32>(valid);
            normalizer = normalizer * scale + weights.sum([1]).reshape([4, 1]);
            maximum = next;
        }

        // Round weights against the split's own maximum before rescaling the two contributions.
        let next = merged_maximum.max(maximum);
        let previous_scale = (merged_maximum - next).exp();
        let split_scale = (maximum - next).exp();
        merged_weighted = merged_weighted * previous_scale + weighted * split_scale;
        merged_normalizer = merged_normalizer * previous_scale + normalizer * split_scale;
        merged_maximum = next;
    }

    output.store(((merged_weighted / merged_normalizer.max(1.0)) as bf16).reshape([1, 4, 128]));
}

/// One pair of contiguous 16-token pages of 128 BF16 channels.
const PAGE_PAIR_BYTES: u32 = 2 * 16 * 128 * 2;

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

    /// Number of page pairs available to the copy warp.
    stages: u32,
}

impl PtxKernel {
    /// Generates an `sm_100a` implementation of [`paged_attention`](mod@paged_attention) with one to three slots.
    /// Use 16-byte aligned arrays at launch. Both dots use `BF16` inputs with `F32` accumulators. Warp reductions
    /// and approximate exponentials can round differently from the portable implementation.
    ///
    /// When `STAGES` divides the number of splits, one warp per slot processes independent splits. The first
    /// warp merges the results in split order. Otherwise a single warp consumes all slots in order.
    ///
    /// ```rust
    /// use ryft_core::{ArrayType, DataType};
    /// use ryft_cuda::kernels::cutile::blackwell::paged_attention;
    /// use ryft_cuda::kernels::cutile::{Options, PtxKernel};
    /// use ryft_kernels::KernelSchedule;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let queries = ArrayType::new_static(DataType::BF16, [2, 32, 128]);
    /// let pool = ArrayType::new_static(DataType::BF16, [8, 64, 16, 128]);
    /// let table = ArrayType::new_static(DataType::U32, [2, 6, 2]);
    /// let lengths = ArrayType::new_static(DataType::U32, [2, 6]);
    /// let definition = paged_attention::definition(&queries, &pool, &pool, &table, &lengths)?;
    /// let kernel = definition.verify()?;
    /// let binding = PtxKernel::paged_attention::<3>(&kernel, &KernelSchedule::new())?;
    /// let options = Options::new().with_ptx(binding);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects a different program, an empty pool, extents outside the native indexing range and incompatible
    /// scheduling requests.
    pub fn paged_attention<const STAGES: usize>(
        kernel: &VerifiedKernel<'_>,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        let invalid = |message: &str| Error::Invalid { message: message.into() };
        if !(1..=3).contains(&STAGES)
            || schedule.pipeline_stages().is_some_and(|stages| stages.get() != STAGES)
            || schedule.producer_warps().is_some_and(|warps| warps.get() != 1)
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

        // The dense ABI bounds the element count of every array by i32::MAX. The physical page index,
        // the flattened table offset and the final step increment therefore fit in u32.
        let abi = Self::abi(kernel, false, 0)?;
        let expected = paged_attention::definition(
            &queries.r#type(),
            &keys.r#type(),
            &values.r#type(),
            &table.r#type(),
            &lengths.r#type(),
        )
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
        };
        let (code, bytes) = pipeline.source();
        let warps = Warps::Compute(pipeline.consumers());
        let artifact = Self::local_artifact(abi, code, launch_grid(kernel)?[0], warps, bytes)?;

        // SAFETY: The matched program has independent output tiles and full contiguous pages. Both roles bound
        // every indirect read, advance once per page and synchronize before the producer reuses a slot.
        unsafe { Self::bind(kernel, artifact) }
    }
}

impl Attention {
    /// When complete groups of splits fit, give each compute warp exclusive ownership of one slot. Otherwise
    /// one consumer walks the ring in table order. A later reader must never observe an earlier barrier phase.
    fn consumers(&self) -> u32 {
        if self.splits.is_multiple_of(self.stages) { self.stages } else { 1 }
    }

    /// The copy and compute warps use the same read-only table. An out-of-range tile is zero-padded. Redirect
    /// the physical transfer to page zero and mask the copied bits before either multiplication.
    fn page(&self, code: &mut String, index: &str) {
        writeln!(
            code,
            "add.u32 page, origin, {};
             mul.wide.u32 offset, page, 4;
             add.u64 address, metadata, offset;
             ld.global.u32 page, [address];
             setp.lt.u32 present, page, {};
             @!present mov.u32 page, 0;",
            index, self.pages,
        )
        .unwrap();
    }

    /// Produces whole pages and releases each pair with one transaction-counted barrier.
    fn source(&self) -> (String, u32) {
        let ring = Ring::new(self.stages, PAGE_PAIR_BYTES);
        let consumers = self.consumers();
        let warps = Warps::Compute(consumers);
        let mut code = warps
            .entry(&[("queries", 3), ("keys", 4), ("values", 4), ("table", 3), ("lengths", 2), ("output", 3)], &[]);
        warps.roles(&mut code);
        writeln!(
            code,
            ".reg .b32 page, origin, head, dst;
             .reg .b64 metadata, key_pool, value_pool, key_ptr, value_ptr;
             .reg .pred present;
             div.u32 origin, index, {heads};
             mul.lo.u32 origin, origin, {steps};
             rem.u32 head, index, {heads};
             ld.param.u64 metadata, [table];
             mov.u32 base, panels;
             add.u32 ready, base, {ready};
             add.u32 done, base, {done};",
            heads = self.heads,
            steps = self.splits * 2,
            ready = ring.ready(),
            done = ring.done(),
        )
        .unwrap();
        ring.initialize(&mut code);
        writeln!(
            code,
            "fence.proxy.async.shared::cta;
             ALLOCATE:
             bar.sync 0;
             mov.u32 phase, 0;
             mov.u32 slot, 0;
             mov.u32 step, 0;
             @consumer bra COMPUTE;
             @!leader bra FINISH;
             ld.param.u64 key_pool, [keys];
             ld.param.u64 value_pool, [values];"
        )
        .unwrap();
        ring.acquire(&mut code);
        if consumers > 1 {
            // Within each group, issue every first page before starting on the second pages.
            let group = 2 * consumers;
            writeln!(
                code,
                ".reg .b32 logical, start;
                 rem.u32 logical, step, {group};
                 sub.u32 start, step, logical;
                 mad.lo.u32 logical, slot, 2, phase;
                 add.u32 logical, logical, start;"
            )
            .unwrap();
            self.page(&mut code, "logical");
        } else {
            self.page(&mut code, "step");
        }
        writeln!(
            code,
            "mad.lo.u32 page, head, {}, page;
             mul.wide.u32 offset, page, 4096;
             add.u64 key_ptr, key_pool, offset;
             add.u64 value_ptr, value_pool, offset;",
            self.pages,
        )
        .unwrap();
        ring.transfer(&mut code, "", [Transfer::Linear("key_ptr"), Transfer::Linear("value_ptr")]);
        advance(&mut code, self.stages);
        writeln!(code, "setp.lt.u32 first, step, {};\n@first bra COPY;\nbra FINISH;", self.splits * 2).unwrap();
        self.compute(&mut code, ring.end());
        writeln!(code, "FINISH:\nbar.sync 0;\nret;\n}}").unwrap();
        (code, ring.end() + if consumers > 1 { consumers * SPLIT_BYTES } else { 0 })
    }

    /// A group of four lanes owns one query. The low half of the warp writes the four distinct rows.
    /// Both halves participate in every shuffle, matrix load and multiplication.
    fn compute(&self, code: &mut String, scratch: u32) {
        let consumers = self.consumers();
        writeln!(
            code,
            "COMPUTE:
             .reg .b32 group_id, quad, channel, query_offset, fragment, token, length, position, half_page;
             .reg .b32 q<16>, k<2>, v<2>, w<2>, mask<2>, bits, kv, key, value, packed;
             .reg .b64 sizes, result;
             .reg .pred live<4>, odd, duplicate;
             .reg .f32 lo<4>, hi<4>, dot<4>, weight<4>, partial<32>, total<32>;
             .reg .f32 maximum, normalizer, merged, denominator, next, factor, term, sum, scale;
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
             mov.f32 denominator, 0f00000000;"
        )
        .unwrap();

        for i in 0..16 {
            writeln!(code, "ld.global.b32 q{i}, [address+{}];", 16 * i).unwrap();
        }
        for i in 0..32 {
            writeln!(code, "mov.f32 total{i}, 0f00000000;").unwrap();
        }

        if consumers > 1 {
            writeln!(
                code,
                ".reg .b32 summary, start_summary, remaining;
                 .reg .pred follower;
                 shr.u32 slot, tid, 5;
                 shl.b32 step, slot, 1;
                 setp.ne.u32 follower, slot, 0;
                 mad.lo.u32 start_summary, lane, 4, base;
                 add.u32 start_summary, start_summary, {scratch};"
            )
            .unwrap();
        }
        writeln!(
            code,
            "SPLIT:
             mov.f32 maximum, 0fFF7FFFFF;
             mov.f32 normalizer, 0f00000000;
             add.u32 position, origin, step;
             shr.u32 position, position, 1;
             mul.wide.u32 offset, position, 4;
             add.u64 address, sizes, offset;
             ld.global.u32 length, [address];"
        )
        .unwrap();
        for i in 0..32 {
            writeln!(code, "mov.f32 partial{i}, 0f00000000;").unwrap();
        }
        writeln!(code, "PAGE:").unwrap();
        self.page(code, "step");
        writeln!(
            code,
            "and.b32 half_page, step, 1;
             setp.ne.u32 odd, half_page, 0;
             mad.lo.u32 token, half_page, 8, quad;
             shl.b32 token, token, 1;
             mad.lo.u32 kv, slot, {PAGE_PAIR_BYTES}, base;
             mad.lo.u32 fragment, group_id, 256, channel;
             add.u32 key, kv, fragment;
             and.b32 fragment, lane, 15;
             mad.lo.u32 value, fragment, 256, kv;
             add.u32 value, value, 4096;"
        )
        .unwrap();
        for (i, delta) in [0, 1, 8, 9].into_iter().enumerate() {
            writeln!(code, "add.u32 position, token, {delta};\nsetp.lt.u32 live{i}, position, length;").unwrap();
        }
        wait(code);
        Self::scores(code);
        Self::weighted_values(code);
        release(code, "done");
        if consumers > 1 {
            writeln!(
                code,
                "xor.b32 phase, phase, 1;
                 add.u32 step, step, 1;
                 @!odd bra PAGE;"
            )
            .unwrap();
            self.publish(code);
        } else {
            advance(code, self.stages);
            writeln!(code, "@!odd bra PAGE;").unwrap();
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
        for i in 0..32 {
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
                 bar.sync 1, {};
                 add.u32 step, step, {};",
                32 * consumers,
                2 * (consumers - 1),
            )
            .unwrap();
        }
        writeln!(
            code,
            "setp.lt.u32 first, step, {};
             @first bra SPLIT;
             setp.ge.u32 duplicate, tid, 16;
             @duplicate bra FINISH;
             max.NaN.f32 denominator, denominator, 0f3F800000;",
            self.splits * 2,
        )
        .unwrap();
        for i in 0..16 {
            writeln!(
                code,
                "div.rn.f32 term, total{}, denominator;
                 div.rn.f32 sum, total{}, denominator;
                 cvt.rn.bf16x2.f32 packed, sum, term;
                 st.global.b32 [result+{}], packed;",
                2 * i,
                2 * i + 1,
                16 * i,
            )
            .unwrap();
        }
    }

    /// Share one split per warp. The first warp merges the summaries in program order. The second barrier
    /// at REUSE keeps later splits from overwriting a summary before that warp is done with it.
    fn publish(&self, code: &mut String) {
        writeln!(
            code,
            "setp.ge.u32 duplicate, lane, 16;
             mad.lo.u32 summary, slot, {SPLIT_BYTES}, start_summary;"
        )
        .unwrap();
        let values = ["maximum".to_owned(), "normalizer".to_owned()]
            .into_iter()
            .chain((0..32).map(|i| format!("partial{i}")));
        for (index, value) in values.clone().enumerate() {
            writeln!(code, "@!duplicate st.shared.f32 [summary+{}], {value};", 64 * index).unwrap();
        }
        writeln!(
            code,
            "bar.sync 1, {};
             @follower bra REUSE;
             mov.u32 remaining, {};
             mov.u32 summary, start_summary;
             MERGE:",
            32 * self.consumers(),
            self.consumers(),
        )
        .unwrap();
        for (index, value) in values.enumerate() {
            writeln!(code, "@!duplicate ld.shared.f32 {value}, [summary+{}];", 64 * index).unwrap();
        }
    }

    /// Each lane accumulates two adjacent logits in each half of the page. Keep the denominator in F32
    /// even though the value multiplication below consumes rounded BF16 weights.
    fn scores(code: &mut String) {
        for slice in 0..8 {
            let a = format!("q{}", 2 * slice);
            let b = format!("q{}", 2 * slice + 1);
            for (result, offset) in [("lo", 0), ("hi", 2048)] {
                for i in 0..2 {
                    writeln!(code, "ld.shared.b32 k{i}, [key+{}];", offset + 32 * slice + 16 * i).unwrap();
                    writeln!(code, "@!present mov.b32 k{i}, 0;").unwrap();
                }
                multiply_half(code, [&a, &b], ["k0", "k1"], result, slice != 0);
            }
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

    /// Transpose two eight-token halves together. Remove invalid BF16 lanes before the dot so padding containing
    /// NaNs cannot affect the weighted sum even when the corresponding weight vanishes.
    fn weighted_values(code: &mut String) {
        for i in 0..2 {
            let even = 2 * i;
            let odd = even + 1;
            writeln!(
                code,
                "cvt.rn.bf16x2.f32 w{i}, weight{odd}, weight{even};
                 selp.b32 mask{i}, 0x0000ffff, 0, live{even};
                 selp.b32 bits, 0xffff0000, 0, live{odd};
                 or.b32 mask{i}, mask{i}, bits;
                 @!present mov.b32 mask{i}, 0;"
            )
            .unwrap();
        }
        for tile in 0..16 {
            writeln!(
                code,
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{v0, v1}}, [value+{}];
                 and.b32 v0, v0, mask0;
                 and.b32 v1, v1, mask1;",
                16 * tile,
            )
            .unwrap();
            multiply_half(code, ["w0", "w1"], ["v0", "v1"], "dot", false);
            for i in 0..2 {
                let j = tile * 2 + i;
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

    use ryft_core::{Array, ArrayType, DataType, bf16};
    use ryft_kernels::KernelDefinition;

    use crate::kernels::cutile::blackwell::tests::{compare, data};
    use crate::kernels::cutile::{Assembly, Options, Target};

    use super::*;

    /// Two rows, two key/value heads and variable split count.
    fn definition(splits: usize) -> KernelDefinition {
        let queries = ArrayType::new_static(DataType::BF16, [2, 8, 128]);
        let pool = ArrayType::new_static(DataType::BF16, [2, 4, 16, 128]);
        let table = ArrayType::new_static(DataType::U32, [2, splits, 2]);
        let lengths = ArrayType::new_static(DataType::U32, [2, splits]);
        paged_attention::definition(&queries, &pool, &pool, &table, &lengths).unwrap()
    }

    #[test]
    fn test_ptx_kernel_paged_attention() {
        for (splits, threads, scratch) in [(1, 64, 0), (2, 96, 4352), (3, 64, 0), (4, 96, 4352)] {
            let definition = definition(splits);
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new();
            let binding = PtxKernel::paged_attention::<2>(&kernel, &schedule).unwrap();
            let launch = binding.artifact().launch_dimensions();
            assert_eq!(launch.grid(), [4, 1, 1]);
            assert_eq!(launch.block(), [threads, 1, 1]);
            assert_eq!(launch.dynamic_shared_memory_bytes(), 16_416 + scratch);
            let source = std::str::from_utf8(binding.artifact().image()).unwrap();
            assert_eq!(source.matches("cp.async.bulk.shared").count(), 2);
            assert_eq!(source.matches("mma.sync.aligned.m16n8k16").count(), 32);
            let options = Options::new().with_ptx(binding);
            Assembly::new(&kernel, None, Target::new(10, 0).unwrap(), &options, &schedule).unwrap();
            assert!(matches!(
                Assembly::new(&kernel, None, Target::new(9, 0).unwrap(), &options, &schedule),
                Err(Error::Invalid { message })
                    if message == "PTX binding differs from the kernel, target or shard policy",
            ));
        }
    }

    #[test]
    fn test_ptx_kernel_paged_attention_contract() {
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

        let definition = definition(2);
        let parameters = definition.operation().parameters();
        let input = |index: usize| parameters[index].r#type().into_owned();
        let copy = identity::definition(&input(0), &input(1), &input(2), &input(3), &input(4)).unwrap();
        let kernel = copy.verify().unwrap();

        assert!(matches!(
            PtxKernel::paged_attention::<2>(&kernel, &KernelSchedule::new()),
            Err(Error::Invalid { message })
                if message == "the verified program differs from the requested paged attention",
        ));
    }

    #[test]
    fn test_ptx_kernel_paged_attention_schedule() {
        let definition = definition(1);
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let two = NonZeroUsize::new(2).unwrap();
        for result in [
            PtxKernel::paged_attention::<0>(&kernel, &schedule),
            PtxKernel::paged_attention::<4>(&kernel, &schedule),
            PtxKernel::paged_attention::<1>(&kernel, &schedule.with_pipeline_stages(two)),
            PtxKernel::paged_attention::<1>(&kernel, &schedule.with_producer_warps(two)),
            PtxKernel::paged_attention::<1>(&kernel, &schedule.with_buffering_depth(two)),
            PtxKernel::paged_attention::<1>(&kernel, &schedule.with_persistent_workers(two)),
            PtxKernel::paged_attention::<1>(&kernel, &schedule.with_maximum_scratch_bytes(4096)),
        ] {
            assert!(
                matches!(result, Err(Error::Invalid {message}) if message == "unsupported Blackwell attention schedule")
            );
        }
    }

    #[test]
    #[ignore = "requires a B200 and the CUDA compiler tools"]
    fn test_ptx_kernel_paged_attention_execution() {
        for splits in [1, 2, 3, 6] {
            println!("attention split count {splits}");
            check_attention(splits);
        }
    }

    /// Compares a short, two-row request and longer split reductions.
    fn check_attention(splits: usize) {
        let (rows, heads, pages) = if splits == 1 { (2, 8, 4) } else { (3, 2, 5) };
        let queries = data(&[rows, 4 * heads, 128], 3);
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
        let keys = pool(7);
        let values = pool(17);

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
        let definition = paged_attention::definition(
            &queries.r#type(),
            &keys.r#type(),
            &values.r#type(),
            &table.r#type(),
            &lengths.r#type(),
        )
        .unwrap();

        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let bindings = vec![
            (PtxKernel::paged_attention::<1>(&kernel, &schedule).unwrap(), schedule),
            (PtxKernel::paged_attention::<2>(&kernel, &schedule).unwrap(), schedule),
            (PtxKernel::paged_attention::<3>(&kernel, &schedule).unwrap(), schedule),
        ];

        compare(definition, vec![queries, keys, values, table, lengths], bindings);
    }
}
