//! Generate one continuous copy, multiply and reduction sequence per block. The three roles advance independently.
//! The copy warp can overwrite input tiles once the MMA finishes reading them. Reusing a result requires a separate
//! acknowledgement from every consumer warp, even if a newer pair of inputs is already available.

use std::fmt::Write;

use ryft_core::DataType;
use ryft_cuda::kernels::cutile::blackwell::{Ring, TensorMemory, Warps, advance, release, wait};

use super::{MatrixKind, MatrixPipeline};

/// A pair of `128 × 128` half-precision tiles. Each tensor map supplies two swizzled `128 × 64` halves.
const PAIR_BYTES: u32 = 2 * 128 * 128 * 2;

/// Each entry is an eight-byte shared-memory barrier. A result can share the input completion barrier when both
/// rings wrap together. Otherwise, each ring needs its own completion signal and phase.
struct Barriers {
    /// Both operand transfers have finished.
    loaded: u32,

    /// The matrix unit no longer reads either input.
    consumed: u32,

    /// The product is available in tensor memory.
    produced: u32,

    /// All four consumers have read the product.
    released: u32,

    /// Shared slot for the address returned by the tensor-memory allocator.
    allocation: u32,
}

impl MatrixPipeline {
    /// The result ring can share the input completion event when they advance in lockstep.
    fn barriers(&self) -> Barriers {
        let ring = Ring::new(self.inputs, PAIR_BYTES);
        let loaded = ring.ready();
        let consumed = ring.done();
        let produced = if self.inputs == self.results { consumed } else { ring.end() };
        let released = produced + 8 * self.results;
        Barriers { loaded, consumed, produced, released, allocation: released + 8 * self.results }
    }

    /// Dynamic shared memory includes the allocation address after the last barrier.
    pub(super) fn shared_bytes(&self) -> u32 {
        self.barriers().allocation + 8
    }

    /// Each group runs adjacent rows of one column before moving to the next column. An integral number of groups
    /// fits each shard, so adding the first program of the shard before decoding yields absolute coordinates.
    fn coordinates(&self) -> String {
        let shift = self.group.trailing_zeros();
        let mask = self.group - 1;
        let columns = self.columns;
        let group = self.group;
        format!(
            "shr.u32 tmp, index, {shift};
             rem.u32 col, tmp, {columns};
             div.u32 row, tmp, {columns};
             and.b32 tmp, index, {mask};
             mad.lo.u32 row, row, {group}, tmp;"
        )
    }

    /// Reserve space in powers of two. The fourth quarter is unused for three results.
    pub(super) fn source(&self) -> String {
        let barriers = self.barriers();
        let memory = TensorMemory::new(128 * self.results);
        let steps = self.steps;
        let last = self.programs - 1;
        let coordinates = self.coordinates();
        let (mut code, offset) = match self.kind {
            MatrixKind::Gathered => (
                Warps::MATRIX.entry(&[("left", 2), ("right", 2), ("gathered", 2), ("output", 2)], &["rows", "weights"]),
                "ld.param.u32 tmp, [first_program];\nadd.u32 index, index, tmp;",
            ),
            MatrixKind::Local { .. } => (Warps::MATRIX.entry(&[("left", 2), ("right", 2), ("output", 2)], &[]), ""),
        };

        writeln!(
            code,
            ".reg .b32 row, col, ack, allocation, tm, grid, limit, part;
             .reg .pred more;
             mov.u32 grid, %nctaid.x;
             mov.u32 part, 0;
             sub.u32 tmp, {}, index;
             div.u32 tmp, tmp, grid;
             mad.lo.u32 limit, tmp, {}, {};
             {}
             {}
             mov.u32 base, panels;
             add.u32 ready, base, {};
             add.u32 done, ready, {};
             add.u32 ack, done, {};
             add.u32 allocation, ack, {};
             .reg .pred issuer; setp.ge.u32 issuer, tid, 160;
             setp.lt.u32 consumer, tid, 128;
             setp.eq.u32 leader, lane, 0;",
            last,
            steps,
            steps,
            offset,
            coordinates,
            barriers.loaded,
            barriers.consumed - barriers.loaded,
            barriers.released - barriers.consumed,
            barriers.allocation - barriers.released,
        )
        .unwrap();

        if self.inputs == self.results {
            Ring::new(self.inputs, PAIR_BYTES).initialize(&mut code);
            writeln!(code, "mbarrier.init.shared::cta.b64 [tmp+{}], 4;", self.inputs * 16,).unwrap();
        } else {
            code.push_str(
                ".reg .b32 result_ready, result_phase;
                 mov.u32 result_phase, 0;
                 add.u32 result_ready, done, ",
            );

            writeln!(code, "{};", barriers.produced - barriers.consumed).unwrap();
            code.push_str(
                "setp.ne.u32 complete, tid, 0;
                @complete bra ALLOCATE;\n",
            );

            for (name, count, arrivals) in [
                ("ready", self.inputs, 1),
                ("done", self.inputs, 1),
                ("result_ready", self.results, 1),
                ("ack", self.results, 4),
            ] {
                for slot in 0..count {
                    writeln!(code, "mbarrier.init.shared::cta.b64 [{}+{}], {};", name, slot * 8, arrivals).unwrap();
                }
            }
        }

        memory.allocate(&mut code);
        writeln!(
            code,
            "mov.u32 phase, 0;
             mov.u32 slot, 0;
             mov.u32 step, 0;
             @consumer bra ADD;"
        )
        .unwrap();

        match self.kind {
            MatrixKind::Gathered => {
                writeln!(code, "@!leader bra FINISH;\n@issuer bra MULTIPLY;").unwrap();
                self.copies(&mut code);
            }
            MatrixKind::Local { .. } => {
                writeln!(code, "@!issuer bra DENSE;\n@!leader bra FINISH;\nbra MULTIPLY;").unwrap();
                self.dense_copies(&mut code);
            }
        }

        self.products(&mut code, &memory);
        self.reduction(&mut code);

        memory.deallocate(&mut code);
        code
    }

    /// Issue four half-tile transfers and count their combined bytes. A slot's first use has no prior reader.
    fn copies(&self, code: &mut String) {
        let count = self.inputs;
        let steps = self.steps;
        let coordinates = self.coordinates();
        let origin = "mul.lo.u32 row, row, 128; mul.lo.u32 col, col, 128; add.u32 n2, col, 64;";

        writeln!(
            code,
            ".reg .b64 a, b;
             .reg .b32 dst, k, k2, n2;
             ld.param.u64 a, [rows];
             ld.param.u64 b, [weights];
             fence.proxy.tensormap::generic.acquire.sys [a], 128;
             fence.proxy.tensormap::generic.acquire.sys [b], 128;
             {origin}"
        )
        .unwrap();

        let ring = Ring::new(count, PAIR_BYTES);
        ring.acquire(code);
        ring.transfer(
            code,
            "mul.lo.u32 k, part, 128;\nadd.u32 k2, k, 64;\n",
            [("a", "k", "row"), ("a", "k2", "row"), ("b", "col", "k"), ("b", "n2", "k")],
        );

        advance(code, count);

        writeln!(
            code,
            "setp.ge.u32 complete, step, limit;
             @complete bra FINISH;
             rem.u32 part, step, {steps};
             setp.ne.u32 more, part, 0;
             @more bra COPY;
             add.u32 index, index, grid;
             {coordinates}
             {origin}
             bra COPY;"
        )
        .unwrap();
    }

    /// A local launch passes ordinary pointers. Each group of eight lanes fills one 128-byte row in each
    /// half of both operands. XOR the vector index with the low three row bits to match the tensor-map swizzle.
    fn dense_copies(&self, code: &mut String) {
        let left = self.steps as u64 * 256;
        let right = self.columns as u64 * 256;
        let coordinates = self.coordinates();
        let steps = self.steps;
        writeln!(
            code,
            "DENSE:
             .reg .b64 a, b, pa, pb;
             .reg .b32 dst, stride, vector, stripe, count, xrow, ycol;
             ld.param.u64 a, [left];
             ld.param.u64 b, [right];
             shr.u32 stripe, lane, 3;
             and.b32 vector, lane, 7;
             xor.b32 stride, vector, stripe;
             mad.lo.u32 stride, stripe, 8, stride;
             shl.b32 stride, stride, 4;
             shl.b32 vector, vector, 4;"
        )
        .unwrap();
        let ring = Ring::new(self.inputs, PAIR_BYTES);
        ring.acquire(code);
        writeln!(code, "add.u32 dst, dst, stride;").unwrap();
        for (pointer, major, minor, width) in [("a", "row", "part", left), ("b", "part", "col", right)] {
            writeln!(
                code,
                "mad.lo.u32 xrow, {major}, 128, stripe;
                 mad.lo.u32 ycol, {minor}, 256, vector;
                 mul.wide.u32 offset, xrow, {width};
                 cvt.u64.u32 address, ycol;
                 add.u64 offset, offset, address;
                 add.u64 p{pointer}, {pointer}, offset;"
            )
            .unwrap();
        }

        // The second four-row stripe flips bit six of the shared address. Eight rows restore the swizzle.
        writeln!(code, "mov.u32 count, 16;\nSTRIPE:").unwrap();
        for half in 0..2 {
            for (pointer, start, width) in [("pa", 0, left), ("pb", PAIR_BYTES / 2, right)] {
                for side in 0..2 {
                    let offset = start + half * 512 + side * PAIR_BYTES / 4;
                    let column = side * 128;
                    writeln!(code, "cp.async.cg.shared.global [dst+{offset}], [{pointer}+{column}], 16;").unwrap();
                }
                writeln!(code, "add.u64 {pointer}, {pointer}, {};", 4 * width).unwrap();
            }
            writeln!(code, "xor.b32 dst, dst, 64;").unwrap();
        }

        writeln!(
            code,
            "cp.async.commit_group;
             cp.async.wait_group 3;
             add.u32 dst, dst, 1024;
             sub.u32 count, count, 1;
             setp.ne.u32 more, count, 0;
             @more bra STRIPE;
             cp.async.wait_all;
             fence.proxy.async.shared::cta;
             bar.warp.sync 0xffffffff;
             @leader mbarrier.arrive.shared::cta.b64 _, [tmp];"
        )
        .unwrap();
        advance(code, self.inputs);
        writeln!(
            code,
            "setp.ge.u32 complete, step, limit;
             @complete bra FINISH;
             rem.u32 part, step, {steps};
             setp.ne.u32 more, part, 0;
             @more bra COPY;
             add.u32 index, index, grid;
             {coordinates}
             bra COPY;"
        )
        .unwrap();
    }

    /// Unroll just the issuer over one common period. Each input and output ring flips parity on its own wrap.
    /// Ending a tile has no effect on this sequence. The final partial period stops at exactly the block's limit.
    fn products(&self, code: &mut String, memory: &TensorMemory) {
        let separate = self.inputs != self.results;
        let read_phase = if separate { "result_phase" } else { "phase" };

        // The instruction descriptor selects each operand's precision in bits 7 and 10. Bit 4 keeps the
        // accumulator in `F32` for both formats. The swizzle and the 16-bit input tile layout stay the same.
        let format = u32::from(self.input == DataType::BF16);
        let descriptor = 0x08210010 | (format << 7) | (format << 10);
        writeln!(
            code,
            "MULTIPLY:
             .reg .b64 lhs, rhs;
             .reg .b32 product, descriptor;
             .reg .pred accumulate;
             mov.u32 descriptor, {descriptor:#010x};
             ISSUE:"
        )
        .unwrap();

        let mut step = 0;
        loop {
            let input = step % self.inputs;
            let output = if separate { (step % self.results).to_string() } else { "slot".to_owned() };
            writeln!(code, "{{ mov.u32 slot, {input};").unwrap();
            wait(code);
            writeln!(
                code,
                "mad.lo.u32 tmp, {}, 8, ack;
                 xor.b32 previous, {}, 1;
                 setp.lt.u32 first, step, {};
                 @first bra DOT;
                 WAIT_ADD:
                 mbarrier.try_wait.parity.shared::cta.b64 complete, [tmp], previous;
                 @!complete bra WAIT_ADD;
                 DOT:
                 tcgen05.fence::after_thread_sync;
                 mad.lo.u32 product, {}, 128, tm;
                 mad.lo.u32 tmp, slot, {}, base;
                 shr.u32 tmp, tmp, 4;
                 cvt.u64.u32 lhs, tmp;
                 add.u64 rhs, lhs, 0x4000404004000800;
                 add.u64 lhs, lhs, 0x4000404000000000;
                 mov.pred accumulate, 0;",
                output, read_phase, self.results, output, PAIR_BYTES,
            )
            .unwrap();

            memory.multiply(code);

            writeln!(
                code,
                "mad.lo.u32 tmp, slot, 8, done;
                 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [tmp];"
            )
            .unwrap();

            if separate {
                writeln!(
                    code,
                    "mad.lo.u32 tmp, {output}, 8, result_ready;
                     tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [tmp];"
                )
                .unwrap();
            }

            writeln!(
                code,
                "}}
                 add.u32 step, step, 1;
                 setp.ge.u32 complete, step, limit;
                 @complete bra FINISH;"
            )
            .unwrap();

            step += 1;

            if step.is_multiple_of(self.inputs) {
                writeln!(code, "xor.b32 phase, phase, 1;").unwrap();
            }

            if separate && step.is_multiple_of(self.results) {
                writeln!(code, "xor.b32 result_phase, result_phase, 1;").unwrap();
            }

            if step.is_multiple_of(self.inputs) && step.is_multiple_of(self.results) {
                break;
            }
        }

        writeln!(code, "bra ISSUE;").unwrap();
    }

    /// Read four fragments per warp. The ordered additions run in registers, leaving tensor memory free as soon
    /// as all lanes have read it. Reset the accumulator only after storing a complete output tile.
    fn reduction(&self, code: &mut String) {
        let ready = if self.inputs == self.results { "done" } else { "result_ready" };
        let steps = self.steps;
        let width = self.columns * 512;
        let coordinates = self.coordinates();
        let values = (0..32).map(|i| format!("value{i}")).collect::<Vec<_>>().join(",");

        writeln!(
            code,
            "ADD:
             .reg .b32 value<32>;
             .reg .b64 total<64>, pair;
             .reg .b32 pointer, source;
             and.b32 tmp, tid, 96;
             shl.b32 tmp, tmp, 16;
             add.u32 pointer, tm, tmp;
             CLEAR:"
        )
        .unwrap();

        for i in 0..64 {
            writeln!(code, "mov.b64 total{i}, 0;").unwrap();
        }

        writeln!(
            code,
            "REDUCE:
             mad.lo.u32 tmp, slot, 8, {ready};
             WAIT_PRODUCT:
             mbarrier.try_wait.parity.shared::cta.b64 complete, [tmp], phase;
             @!complete bra WAIT_PRODUCT;
             tcgen05.fence::after_thread_sync;
             mad.lo.u32 source, slot, 128, pointer;"
        )
        .unwrap();

        let mut stores = String::new();
        for chunk in 0..4 {
            let offset = (chunk / 2) * (16 << 16) + chunk % 2 * 64;
            writeln!(code, "tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{values}}}, [source+{offset}];").unwrap();
            writeln!(code, "tcgen05.wait::ld.sync.aligned;").unwrap();
            for i in 0..16 {
                let k = chunk * 16 + i;
                writeln!(code, "mov.b64 pair, {{value{}, value{}}};", 2 * i, 2 * i + 1).unwrap();
                writeln!(code, "add.rn.f32x2 total{k}, total{k}, pair;").unwrap();
                let row = (k / 32) * 16 + (k % 2) * 8;
                let offset = row * width + k / 2 % 16 * 32;
                if matches!(self.kind, MatrixKind::Local { relu: true }) {
                    writeln!(
                        stores,
                        "mov.b64 {{value0, value1}}, total{k};
                         max.NaN.f32 value0, value0, 0f00000000;
                         max.NaN.f32 value1, value1, 0f00000000;
                         mov.b64 total{k}, {{value0, value1}};"
                    )
                    .unwrap();
                }
                writeln!(stores, "st.global.cs.b64 [address+{offset}], total{k};").unwrap();
            }
        }

        writeln!(code, "tcgen05.fence::before_thread_sync;").unwrap();
        release(code, "ack");
        advance(code, self.results);

        writeln!(
            code,
            "rem.u32 part, step, {steps};
             setp.ne.u32 more, part, 0;
             @more bra REDUCE;
             .reg .b32 x, y;
             and.b32 x, tid, 96;
             shr.u32 tmp, lane, 2;
             add.u32 x, x, tmp;
             and.b32 y, lane, 3;
             shl.b32 y, y, 3;
             mad.lo.u32 x, row, 128, x;
             mul.wide.u32 offset, x, {width};
             mad.lo.u32 y, col, 512, y;
             cvt.u64.u32 address, y;
             add.u64 offset, offset, address;
             ld.param.u64 address, [output];
             add.u64 address, address, offset;
             {stores}
             setp.ge.u32 complete, step, limit;
             @complete bra FINISH;
             add.u32 index, index, grid;
             {coordinates}
             bra CLEAR;"
        )
        .unwrap();
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use super::*;

    /// Five products per tile force the rings to carry their cursors across tile boundaries.
    fn pipeline(inputs: u32, results: u32) -> MatrixPipeline {
        MatrixPipeline {
            kind: MatrixKind::Gathered,
            input: DataType::BF16,
            programs: 12,
            group: 4,
            columns: 3,
            steps: 5,
            inputs,
            results,
        }
    }

    #[test]
    fn test_matrix_pipeline_shared_bytes() {
        // Two operand pairs occupy 128 KiB. Equal depths let one barrier signal both input and result completion.
        let shared = pipeline(2, 2);
        let Barriers { loaded, consumed, produced, released, allocation } = shared.barriers();
        assert_eq!([loaded, consumed, produced, released, allocation], [131_072, 131_088, 131_088, 131_104, 131_120]);
        assert_eq!(shared.shared_bytes(), 131_128);

        let separate = pipeline(2, 3);
        let Barriers { loaded, consumed, produced, released, allocation } = separate.barriers();
        assert_eq!([loaded, consumed, produced, released, allocation], [131_072, 131_088, 131_104, 131_128, 131_152]);
        assert_eq!(separate.shared_bytes(), 131_160);
    }

    #[test]
    fn test_matrix_pipeline_coordinates() {
        let coordinates = pipeline(2, 3).coordinates();
        assert_eq!(
            coordinates.lines().map(str::trim).collect::<Vec<_>>().join("\n"),
            indoc! {"
                shr.u32 tmp, index, 2;
                rem.u32 col, tmp, 3;
                div.u32 row, tmp, 3;
                and.b32 tmp, index, 3;
                mad.lo.u32 row, row, 4, tmp;"
            },
        );
    }

    #[test]
    fn test_matrix_pipeline_source() {
        // Allocate a power of two columns and release exactly the same allocation after the final block barrier.
        for (results, columns) in [(1, 128), (2, 256), (3, 512), (4, 512)] {
            let code = pipeline(2, results).source();
            let allocation = code
                .lines()
                .map(str::trim)
                .filter(|line| {
                    line.starts_with("tcgen05.alloc.") || *line == "bar.sync 0;" || line.starts_with("tcgen05.dealloc.")
                })
                .collect::<Vec<_>>();
            assert_eq!(
                allocation,
                [
                    format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [allocation], {columns};"),
                    "bar.sync 0;".to_owned(),
                    "bar.sync 0;".to_owned(),
                    format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 tm, {columns};"),
                ],
            );
        }

        // Count this block's local steps before applying the shard offset to the program index.
        let code = pipeline(2, 3).source();
        let limits = code.lines().map(str::trim).skip_while(|line| !line.starts_with("sub.u32 tmp,")).take(5);
        assert_eq!(
            limits.collect::<Vec<_>>().join("\n"),
            indoc! {"
                sub.u32 tmp, 11, index;
                div.u32 tmp, tmp, grid;
                mad.lo.u32 limit, tmp, 5, 5;
                ld.param.u32 tmp, [first_program];
                add.u32 index, index, tmp;"
            },
        );
    }

    #[test]
    fn test_matrix_pipeline_source_barriers() {
        // Every result slot needs acknowledgements from all four consumer warps.
        let shared = pipeline(2, 2).source();
        let separate = pipeline(2, 3).source();
        let initializers = |code: &str| {
            code.lines()
                .filter_map(|line| line.trim().strip_prefix("mbarrier.init.shared::cta.b64 "))
                .collect::<Vec<_>>()
                .join("\n")
        };

        assert_eq!(
            initializers(&shared),
            indoc! {"
                [tmp], 1;
                [tmp+16], 1;
                [tmp+32], 4;"
            },
        );
        assert_eq!(
            initializers(&separate),
            indoc! {"
                [ready+0], 1;
                [ready+8], 1;
                [done+0], 1;
                [done+8], 1;
                [result_ready+0], 1;
                [result_ready+8], 1;
                [result_ready+16], 1;
                [ack+0], 4;
                [ack+8], 4;
                [ack+16], 4;"
            },
        );
    }

    #[test]
    fn test_matrix_pipeline_copies() {
        let mut code = String::new();
        pipeline(2, 3).copies(&mut code);

        // The left map advances along the contraction dimension and the right map along the column dimension.
        let (_, transfers) = code.split_once("LOAD:").unwrap();
        let (transfers, _) = transfers.split_once("add.u32 slot, slot, 1;").unwrap();
        assert_eq!(
            transfers.trim().lines().map(str::trim).collect::<Vec<_>>().join("\n"),
            indoc! {"
                mad.lo.u32 dst, slot, 65536, base;
                mad.lo.u32 tmp, slot, 8, ready;
                mbarrier.arrive.expect_tx.shared::cta.b64 _, [tmp], 65536;
                mul.lo.u32 k, part, 128;
                add.u32 k2, k, 64;
                cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [dst], [a, {k, row}], [tmp];
                add.u32 dst, dst, 16384;
                cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [dst], [a, {k2, row}], [tmp];
                add.u32 dst, dst, 16384;
                cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [dst], [b, {col, k}], [tmp];
                add.u32 dst, dst, 16384;
                cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [dst], [b, {n2, k}], [tmp];"
            },
        );
    }

    #[test]
    fn test_matrix_pipeline_products() {
        for (input, descriptor) in [(DataType::F16, "0x08210010"), (DataType::BF16, "0x08210490")] {
            let mut code = String::new();
            MatrixPipeline { input, ..pipeline(1, 1) }.products(&mut code, &TensorMemory::new(128));
            let instruction = code.lines().map(str::trim).find(|line| line.starts_with("mov.u32 descriptor,"));
            assert_eq!(instruction.unwrap(), format!("mov.u32 descriptor, {descriptor};"));
        }

        // Each row gives the common period for one input depth and all four result depths.
        for (inputs, periods) in [(1, [1, 2, 3, 4]), (2, [2, 2, 6, 4]), (3, [3, 6, 3, 12])] {
            for (results, period) in (1..=4).zip(periods) {
                let mut code = String::new();
                pipeline(inputs, results).products(&mut code, &TensorMemory::new(512));

                // Each product spans eight slices and crosses the swizzled half-tile boundary once. A block
                // with a partial final period must be able to exit after any complete product.
                assert_eq!(code.matches("tcgen05.mma.").count(), 8 * period);
                assert_eq!(code.matches("add.u64 lhs, lhs, 1018; add.u64 rhs, rhs, 128;").count(), period);
                assert_eq!(code.matches("@complete bra FINISH;").count(), period);

                let shared = inputs == results;
                assert_eq!(code.matches("tcgen05.commit.").count(), if shared { period } else { 2 * period });
                assert_eq!(code.matches("xor.b32 phase, phase, 1;").count(), period / inputs as usize);
                let flips = if shared { 0 } else { period / results as usize };
                assert_eq!(code.matches("xor.b32 result_phase, result_phase, 1;").count(), flips);
            }
        }
    }

    #[test]
    fn test_matrix_pipeline_products_independent_slots() {
        let mut code = String::new();
        pipeline(2, 3).products(&mut code, &TensorMemory::new(512));

        // Reuse each operand pair only after its own completion. Check the result's previous generation before
        // overwriting tensor memory and signal that same slot after issuing the product.
        let mut steps = code.split("{ mov.u32 slot, ").skip(1);
        for (input, result) in [(0, 0), (1, 1), (0, 2), (1, 0), (0, 1), (1, 2)] {
            let step = steps.next().unwrap();
            assert_eq!(step.lines().next().unwrap(), format!("{input};"));
            let slots = step
                .lines()
                .map(str::trim)
                .filter(|line| line.starts_with("mad.lo.u32 ") || line.starts_with("xor.b32 previous,"))
                .collect::<Vec<_>>();
            assert_eq!(
                slots,
                [
                    "mad.lo.u32 tmp, slot, 8, ready;".to_owned(),
                    format!("mad.lo.u32 tmp, {result}, 8, ack;"),
                    "xor.b32 previous, result_phase, 1;".to_owned(),
                    format!("mad.lo.u32 product, {result}, 128, tm;"),
                    "mad.lo.u32 tmp, slot, 65536, base;".to_owned(),
                    "mad.lo.u32 tmp, slot, 8, done;".to_owned(),
                    format!("mad.lo.u32 tmp, {result}, 8, result_ready;"),
                ],
            );
        }
        assert_eq!(steps.next(), None);
    }

    #[test]
    fn test_matrix_pipeline_reduction() {
        let mut code = String::new();
        pipeline(2, 3).reduction(&mut code);

        // All four fragments must finish loading before the warp gives the slot back to the issuer.
        let (reads, writes) = code.split_once("@leader mbarrier.arrive.shared::cta.b64 _, [tmp];").unwrap();
        let fragments = reads.lines().filter_map(|line| line.split_once("[source+").map(|(_, offset)| offset));
        assert_eq!(fragments.collect::<Vec<_>>(), ["0];", "64];", "1048576];", "1048640];"]);
        assert_eq!(reads.matches("tcgen05.wait::ld.sync.aligned;").count(), 4);
        assert_eq!(reads.matches("add.rn.f32x2 ").count(), 64);

        // A lane owns two pairs of rows eight apart. Each column group advances by four pairs of `F32` values.
        let (_, output) = writes.split_once("@more bra REDUCE;").unwrap();
        let mut stores = output.lines().map(str::trim).filter(|line| line.starts_with("st.global."));
        let mut register = 0;
        for rows in [[0, 8], [16, 24]] {
            for column in (0..512).step_by(32) {
                for row in rows {
                    let offset = row * 1536 + column;
                    let expected = format!("st.global.cs.b64 [address+{offset}], total{register};");
                    assert_eq!(stores.next().unwrap(), expected);
                    register += 1;
                }
            }
        }
        assert_eq!(stores.next(), None);
    }
}
