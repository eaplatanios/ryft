//! Generate one continuous copy, multiply and reduction sequence per block. The three roles advance independently.
//! The copy warp can overwrite input tiles once the MMA finishes reading them. Reusing a result requires a separate
//! acknowledgement from every consumer warp, even if a newer pair of inputs is already available.

use std::fmt::Write;

use super::MatrixPipeline;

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
    fn barriers(&self) -> Barriers {
        let loaded = self.inputs * PAIR_BYTES;
        let consumed = loaded + 8 * self.inputs;
        let produced = if self.inputs == self.results { consumed } else { consumed + 8 * self.inputs };
        let released = produced + 8 * self.results;
        Barriers { loaded, consumed, produced, released, allocation: released + 8 * self.results }
    }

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
        let columns = 128 * self.results.next_power_of_two();
        let steps = self.steps;
        let last = self.programs - 1;
        let coordinates = self.coordinates();
        let mut code = String::from(
            ".version 8.8
             .target sm_100a
             .address_size 64
             .extern .shared .align 1024 .b8 panels[];
             .visible .entry ryft_cutile_kernel(",
        );

        // Array pointers and shape/stride scalars precede the two tensor maps and the logical program offset.
        for name in ["left", "right", "gathered", "output"] {
            writeln!(code, ".param .u64 {name},").unwrap();
            for field in 0..4 {
                writeln!(code, ".param .u32 {name}{field},").unwrap();
            }
        }

        writeln!(
            code,
            ".param .u64 rows, .param .u64 weights, .param .u32 first_program)
             .reqntid 192, 1, 1
             {{
             .reg .b32 tid, lane, index, row, col, base, ready, done, ack, allocation, tm;
             .reg .b32 slot, phase, previous, step, tmp;
             .reg .pred leader, consumer, issuer, complete, first, more, wrap;
             .reg .b64 address, offset;
             .reg .b32 grid, limit, part;
             mov.u32 tid, %tid.x;
             and.b32 lane, tid, 31;
             mov.u32 index, %ctaid.x;
             mov.u32 grid, %nctaid.x;
             mov.u32 part, 0;
             sub.u32 tmp, {}, index;
             div.u32 tmp, tmp, grid;
             mad.lo.u32 limit, tmp, {}, {};
             ld.param.u32 tmp, [first_program];
             add.u32 index, index, tmp;
             {}
             mov.u32 base, panels;
             add.u32 ready, base, {};
             add.u32 done, ready, {};
             add.u32 ack, done, {};
             add.u32 allocation, ack, {};
             setp.ge.u32 issuer, tid, 160;
             setp.lt.u32 consumer, tid, 128;
             setp.eq.u32 leader, lane, 0;",
            last,
            steps,
            steps,
            coordinates,
            barriers.loaded,
            barriers.consumed - barriers.loaded,
            barriers.released - barriers.consumed,
            barriers.allocation - barriers.released,
        )
        .unwrap();

        if self.inputs == self.results {
            writeln!(
                code,
                "setp.ge.u32 complete, tid, {};
                 @complete bra ALLOCATE;
                 mad.lo.u32 tmp, tid, 8, ready;
                 mbarrier.init.shared::cta.b64 [tmp], 1;
                 mbarrier.init.shared::cta.b64 [tmp+{}], 1;
                 mbarrier.init.shared::cta.b64 [tmp+{}], 4;",
                self.inputs,
                self.inputs * 8,
                self.inputs * 16,
            )
            .unwrap();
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

        writeln!(
            code,
            "fence.proxy.async.shared::cta;
             ALLOCATE:
             @!issuer bra START;
             tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [allocation], {columns};
             tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
             START:
             bar.sync 0;
             ld.shared.u32 tm, [allocation];
             mov.u32 phase, 0;
             mov.u32 slot, 0;
             mov.u32 step, 0;
             @consumer bra ADD;
             @!leader bra FINISH;
             @issuer bra MULTIPLY;"
        )
        .unwrap();

        self.copies(&mut code);
        self.products(&mut code);
        self.reduction(&mut code);

        writeln!(
            code,
            "FINISH:
             bar.sync 0;
             @!issuer bra EXIT;
             tcgen05.dealloc.cta_group::1.sync.aligned.b32 tm, {columns};
             EXIT:
             ret;
             }}"
        )
        .unwrap();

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
             {origin}
             COPY:
             mad.lo.u32 tmp, slot, 8, done;
             xor.b32 previous, phase, 1;
             setp.lt.u32 first, step, {count};
             @first bra LOAD;
             WAIT_READ:
             mbarrier.try_wait.parity.shared::cta.b64 complete, [tmp], previous;
             @!complete bra WAIT_READ;
             LOAD:
             mad.lo.u32 dst, slot, {PAIR_BYTES}, base;
             mad.lo.u32 tmp, slot, 8, ready;
             mbarrier.arrive.expect_tx.shared::cta.b64 _, [tmp], {PAIR_BYTES};
             mul.lo.u32 k, part, 128;
             add.u32 k2, k, 64;"
        )
        .unwrap();

        for (i, (map, x, y)) in
            [("a", "k", "row"), ("a", "k2", "row"), ("b", "col", "k"), ("b", "n2", "k")].into_iter().enumerate()
        {
            if i > 0 {
                writeln!(code, "add.u32 dst, dst, {};", PAIR_BYTES / 4).unwrap();
            }
            writeln!(
                code,
                "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes \
                            [dst], [{map}, {{{x}, {y}}}], [tmp];"
            )
            .unwrap();
        }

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

    /// Unroll just the issuer over one common period. Each input and output ring flips parity on its own wrap.
    /// Ending a tile has no effect on this sequence. The final partial period stops at exactly the block's limit.
    fn products(&self, code: &mut String) {
        let separate = self.inputs != self.results;
        let read_phase = if separate { "result_phase" } else { "phase" };

        code.push_str(
            "MULTIPLY:
             .reg .b64 lhs, rhs;
             .reg .b32 product, descriptor;
             .reg .pred accumulate;
             mov.u32 descriptor, 0x08210490;
             ISSUE:\n",
        );

        let mut step = 0;
        loop {
            let input = step % self.inputs;
            let output = if separate { (step % self.results).to_string() } else { "slot".to_owned() };
            writeln!(
                code,
                "{{ mov.u32 slot, {};
                 mad.lo.u32 tmp, slot, 8, ready;
                 WAIT_LOAD:
                 mbarrier.try_wait.parity.shared::cta.b64 complete, [tmp], phase;
                 @!complete bra WAIT_LOAD;
                 mad.lo.u32 tmp, {}, 8, ack;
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
                input, output, read_phase, self.results, output, PAIR_BYTES,
            )
            .unwrap();

            // Matrix descriptors count 16-byte units. In the 128-byte swizzle the fifth slice starts in the other
            // 16 KiB half of the left operand. The right-hand side input advances by 16 rows every instruction.
            for slice in 0..8 {
                if slice != 0 {
                    let offset = if slice == 4 { 1024 - 6 } else { 2 };
                    writeln!(code, "add.u64 lhs, lhs, {offset}; add.u64 rhs, rhs, 128;").unwrap();
                }

                writeln!(code, "tcgen05.mma.cta_group::1.kind::f16 [product], lhs, rhs, descriptor, accumulate;")
                    .unwrap();

                if slice == 0 {
                    writeln!(code, "mov.pred accumulate, 1;").unwrap();
                }
            }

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
                writeln!(stores, "st.global.cs.b64 [address+{offset}], total{k};").unwrap();
            }
        }

        writeln!(
            code,
            "tcgen05.fence::before_thread_sync;
             bar.warp.sync 0xffffffff;
             mad.lo.u32 tmp, slot, 8, ack;
             @leader mbarrier.arrive.shared::cta.b64 _, [tmp];"
        )
        .unwrap();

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

/// Advance a single warp's ring cursor without ever resetting the absolute step at an output boundary.
fn advance(code: &mut String, count: u32) {
    writeln!(
        code,
        "add.u32 slot, slot, 1;
         setp.eq.u32 wrap, slot, {count};
         @wrap mov.u32 slot, 0;
         @wrap xor.b32 phase, phase, 1;
         add.u32 step, step, 1;"
    )
    .unwrap();
}
