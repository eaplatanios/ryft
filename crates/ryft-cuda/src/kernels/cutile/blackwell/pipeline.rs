//! Building blocks for a block with one copy warp, consumer warps and an optional tensor-memory issuer.
//! All roles use the same register names for their private ring cursors. Shared addresses are byte offsets
//! from `panels`. The transfer size determines both the slot stride and the barrier's transaction count.

use std::fmt::Write;

/// One warp handles all transfers. Only the matrix pipeline requires a separate tensor-memory issuer.
#[derive(Clone, Copy)]
pub(super) enum Warps {
    /// Four consumer warps, one copy warp and one issuer.
    Matrix,

    /// Independent compute warps and one copy warp.
    Compute(u32),
}

impl Warps {
    /// Thread count for both the artifact launch and the entry's required block size.
    pub(super) fn threads(self) -> u32 {
        match self {
            Self::Matrix => 192,
            Self::Compute(count) => 32 * (1 + count),
        }
    }

    /// Emits the flattened cuTile ABI. Only shard launches append tensor maps and a program offset.
    pub(super) fn entry(self, arrays: &[(&str, usize)], maps: &[&str]) -> String {
        let mut code = String::from(
            ".version 8.8
             .target sm_100a
             .address_size 64
             .extern .shared .align 1024 .b8 panels[];
             .visible .entry ryft_cutile_kernel(",
        );

        for (index, (name, rank)) in arrays.iter().enumerate() {
            if index != 0 {
                code.push_str(",\n");
            }

            write!(code, ".param .u64 {name}").unwrap();

            for field in 0..2 * rank {
                write!(code, ",\n.param .u32 {name}{field}").unwrap();
            }
        }

        if !maps.is_empty() {
            for map in maps {
                write!(code, ",\n.param .u64 {map}").unwrap();
            }
            code.push_str(", .param .u32 first_program");
        }

        writeln!(
            code,
            ")
             .reqntid {}, 1, 1
             {{
             .reg .b32 tid, lane, index, base, ready, done;
             .reg .b32 slot, phase, previous, step, tmp;
             .reg .pred leader, consumer, complete, first, wrap;
             .reg .b64 address, offset;
             mov.u32 tid, %tid.x;
             and.b32 lane, tid, 31;
             mov.u32 index, %ctaid.x;",
            self.threads(),
        )
        .unwrap();

        code
    }

    /// Each role occupies complete warps, with a single lane responsible for each warp's acknowledgements.
    pub(super) fn roles(self, code: &mut String) {
        let consumers = match self {
            Self::Matrix => {
                writeln!(code, ".reg .pred issuer; setp.ge.u32 issuer, tid, 160;").unwrap();
                128
            }
            Self::Compute(count) => 32 * count,
        };
        writeln!(
            code,
            "setp.lt.u32 consumer, tid, {consumers};
             setp.eq.u32 leader, lane, 0;"
        )
        .unwrap();
    }
}

/// One asynchronous transaction. A tensor map describes its own box and swizzle.
pub(super) enum Transfer {
    /// A whole, contiguous range at a global address.
    Linear(&'static str),

    /// A two-dimensional box with its fastest-varying coordinate first.
    Tile(&'static str, &'static str, &'static str),
}

/// Equal-size shared tiles followed by one ready and one reuse barrier per slot.
#[derive(Clone, Copy)]
pub(super) struct Ring {
    /// Number of independent tile lifetimes.
    slots: u32,

    /// Shared-memory stride, including every transfer into this slot.
    bytes: u32,
}

impl Ring {
    /// Callers bound the number of slots at admission. Every bulk destination must be 16-byte aligned.
    pub(super) fn new(slots: u32, bytes: u32) -> Self {
        assert!(slots > 0 && bytes > 0 && bytes.is_multiple_of(16));
        assert!(slots as u64 * (bytes as u64 + 16) <= 227 * 1024);
        Self { slots, bytes }
    }

    /// Start of the producer's completion barriers.
    pub(super) fn ready(self) -> u32 {
        self.slots * self.bytes
    }

    /// Start of the consumers' completion barriers.
    pub(super) fn done(self) -> u32 {
        self.ready() + 8 * self.slots
    }

    /// First available shared byte after both barrier arrays.
    pub(super) fn end(self) -> u32 {
        self.done() + 8 * self.slots
    }

    /// One thread initializes both barriers for a slot before the block synchronizes.
    pub(super) fn initialize(self, code: &mut String) {
        writeln!(
            code,
            "setp.ge.u32 complete, tid, {};
             @complete bra ALLOCATE;
             mad.lo.u32 tmp, tid, 8, ready;
             mbarrier.init.shared::cta.b64 [tmp], 1;
             mbarrier.init.shared::cta.b64 [tmp+{}], 1;",
            self.slots,
            self.slots * 8,
        )
        .unwrap();
    }

    /// Waits for the previous reader only on reuse. Leaves the destination and its ready barrier in `dst` and `tmp`.
    pub(super) fn acquire(self, code: &mut String) {
        writeln!(
            code,
            "COPY:
             mad.lo.u32 tmp, slot, 8, done;
             xor.b32 previous, phase, 1;
             setp.lt.u32 first, step, {};
             @first bra LOAD;
             WAIT_READ:
             mbarrier.try_wait.parity.shared::cta.b64 complete, [tmp], previous;
             @!complete bra WAIT_READ;
             LOAD:
             mad.lo.u32 dst, slot, {}, base;
             mad.lo.u32 tmp, slot, 8, ready;",
            self.slots, self.bytes,
        )
        .unwrap();
    }

    /// Accounts for the whole slot once. The last transfer publishes the data to the waiting consumer.
    pub(super) fn transfer<const N: usize>(self, code: &mut String, coordinates: &str, transfers: [Transfer; N]) {
        let bytes = self.bytes / N as u32;
        assert!(bytes.is_multiple_of(16) && bytes * N as u32 == self.bytes);
        writeln!(code, "mbarrier.arrive.expect_tx.shared::cta.b64 _, [tmp], {};", self.bytes).unwrap();
        code.push_str(coordinates);
        for (index, transfer) in transfers.into_iter().enumerate() {
            if index != 0 {
                writeln!(code, "add.u32 dst, dst, {bytes};").unwrap();
            }
            match transfer {
                Transfer::Linear(pointer) => writeln!(
                    code,
                    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst], [{pointer}], {bytes}, [tmp];"
                ),
                Transfer::Tile(map, x, y) => writeln!(
                    code,
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes \
                     [dst], [{map}, {{{x}, {y}}}], [tmp];"
                ),
            }
            .unwrap();
        }
    }
}

/// Waits for the copy warp to publish the current slot.
pub(super) fn wait(code: &mut String) {
    writeln!(
        code,
        "mad.lo.u32 tmp, slot, 8, ready;
         WAIT_LOAD:
         mbarrier.try_wait.parity.shared::cta.b64 complete, [tmp], phase;
         @!complete bra WAIT_LOAD;"
    )
    .unwrap();
}

/// Acknowledges a slot once all lanes in the consuming warp have finished their reads.
pub(super) fn release(code: &mut String, barrier: &str) {
    writeln!(
        code,
        "bar.warp.sync 0xffffffff;
         mad.lo.u32 tmp, slot, 8, {barrier};
         @leader mbarrier.arrive.shared::cta.b64 _, [tmp];"
    )
    .unwrap();
}

/// Advance a single warp's ring cursor without ever resetting the absolute step at an output boundary.
pub(super) fn advance(code: &mut String, count: u32) {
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

/// Multiplies a row-major BF16 fragment by a column-major fragment. The caller needs only the first eight
/// rows, so repeat the upper half of the left operand. The warp instruction still defines four F32 outputs.
pub(super) fn multiply_half(code: &mut String, left: [&str; 2], right: [&str; 2], result: &str, accumulate: bool) {
    let [a, b] = left;
    let [c, d] = right;
    let destination = format!("{{{result}0, {result}1, {result}2, {result}3}}");
    if !accumulate {
        for lane in 0..4 {
            writeln!(code, "mov.f32 {result}{lane}, 0f00000000;").unwrap();
        }
    }
    writeln!(
        code,
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \
         {destination}, {{{a}, {a}, {b}, {b}}}, {{{c}, {d}}}, {destination};"
    )
    .unwrap();
}

/// A block holds its tensor-memory allocation across all persistent iterations.
pub(super) struct TensorMemory(u32);

impl TensorMemory {
    /// Rounds up to a valid allocation. Three 128-column results occupy four quarters.
    pub(super) fn new(columns: u32) -> Self {
        assert!((32..=512).contains(&columns));
        Self(columns.next_power_of_two())
    }

    /// All issuer lanes participate. Other warps wait for the shared address before reading it.
    pub(super) fn allocate(&self, code: &mut String) {
        writeln!(
            code,
            "fence.proxy.async.shared::cta;
             ALLOCATE:
             @!issuer bra START;
             tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [allocation], {};
             tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
             START:
             bar.sync 0;
             ld.shared.u32 tm, [allocation];",
            self.0,
        )
        .unwrap();
    }

    /// Waits for all consumers before the issuer releases the allocation.
    pub(super) fn deallocate(&self, code: &mut String) {
        writeln!(
            code,
            "FINISH:
             bar.sync 0;
             @!issuer bra EXIT;
             tcgen05.dealloc.cta_group::1.sync.aligned.b32 tm, {};
             EXIT:
             ret;
             }}",
            self.0,
        )
        .unwrap();
    }

    /// Issues a fresh 128-wide BF16 contraction into one result, accumulating only within this product.
    pub(super) fn multiply(&self, code: &mut String) {
        // Matrix descriptors count 16-byte units. In the 128-byte swizzle the fifth slice starts in the other
        // 16 KiB half of the left operand. The right-hand side input advances by 16 rows every instruction.
        for slice in 0..8 {
            if slice != 0 {
                let offset = if slice == 4 { 1024 - 6 } else { 2 };
                writeln!(code, "add.u64 lhs, lhs, {offset}; add.u64 rhs, rhs, 128;").unwrap();
            }

            writeln!(code, "tcgen05.mma.cta_group::1.kind::f16 [product], lhs, rhs, descriptor, accumulate;").unwrap();

            if slice == 0 {
                writeln!(code, "mov.pred accumulate, 1;").unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_advance() {
        let mut code = String::new();
        advance(&mut code, 3);
        assert_eq!(
            code.lines().map(str::trim).collect::<Vec<_>>().join("\n"),
            indoc! {"
                add.u32 slot, slot, 1;
                setp.eq.u32 wrap, slot, 3;
                @wrap mov.u32 slot, 0;
                @wrap xor.b32 phase, phase, 1;
                add.u32 step, step, 1;"
            },
        );
    }
}
