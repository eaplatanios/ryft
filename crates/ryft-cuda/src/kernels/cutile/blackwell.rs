//! PTX building blocks for Blackwell devices.
//!
//! Start an entry with [`Warps::entry`], append the instructions and finish with [`Warps::artifact`] on the same
//! warp assignment. Independent warps can use [`multiply_half`] on `sm_100`, `sm_120` and `sm_121`. The
//! [`Warps::MATRIX`] assignment reserves a copy warp and an issuer for [`Ring`] and [`TensorMemory`] on `sm_100a`.
//!
//! These functions emit PTX text using caller-supplied register names and labels. The generator owns instruction
//! selection, control flow, register declarations, shared storage and synchronization. Check the complete program
//! before [binding](crate::kernels::cutile::PtxKernel::bind) the artifact to a verified kernel.

use std::fmt::Write;

use ryft_core::DataType;

use crate::kernels::cutile::{Error, Target};
use crate::{CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions};

/// Warp assignment shared by an entry's PTX header and launch dimensions.
#[derive(Copy, Clone, Debug)]
pub struct Warps {
    /// Threads per block.
    threads: u32,

    /// Exact assembler target, including any architecture-specific suffix.
    architecture: &'static str,
}

impl Warps {
    /// Four consumer warps, one copy warp and one tensor-memory issuer on `sm_100a`.
    pub const MATRIX: Self = Self { threads: 192, architecture: "sm_100a" };

    /// Assigns `count` independent compute warps to each block on `target`. Each warp loads its own operands.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] unless the target is `sm_100`, `sm_120` or `sm_121` and the count is in `1..=32`.
    pub fn compute(count: u32, target: Target) -> Result<Self, Error> {
        let architecture = match target.compute_capability() {
            (10, 0) => "sm_100",
            (12, 0) => "sm_120",
            (12, 1) => "sm_121",
            _ => return Err(Error::Invalid { message: "compute warps require `sm_100`, `sm_120` or `sm_121`".into() }),
        };

        if !(1..=32).contains(&count) {
            return Err(Error::Invalid { message: "expected 1 to 32 compute warps per block".into() });
        }

        Ok(Self { threads: count * 32, architecture })
    }

    /// Opens a `ryft_cutile_kernel` entry with one pointer and two `u32` fields per dimension for each
    /// `(name, rank)` in `arrays`. Non-empty `maps` append the tensor map pointers and the shard's program offset.
    /// The prologue initializes `tid`, `lane` and `index` and declares dynamic shared storage named `panels`.
    ///
    /// # Panics
    ///
    /// Panics if there are more tensor maps than arrays or twice a rank overflows `usize`.
    pub fn entry(self, arrays: &[(&str, usize)], maps: &[&str]) -> String {
        assert!(maps.len() <= arrays.len());
        let mut code = format!(
            ".version 8.8
             .target {}
             .address_size 64
             .extern .shared .align 1024 .b8 panels[];
             .visible .entry ryft_cutile_kernel(",
            self.architecture,
        );

        for (index, (name, rank)) in arrays.iter().enumerate() {
            if index != 0 {
                code.push_str(",\n");
            }

            write!(code, ".param .u64 {name}").unwrap();

            for field in 0..rank.checked_mul(2).expect("array rank exceeds PTX argument indexing range") {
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
            self.threads,
        )
        .unwrap();

        code
    }

    /// Packages the completed [entry](Self::entry) with its launch dimensions. The caller must match the parameter
    /// list to [`abi`](crate::kernels::cutile::PtxKernel::abi) and reserve `shared_bytes` for each block.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cuda`] for a zero block count, empty PTX or a PTX string with an interior NUL.
    pub fn artifact(
        self,
        abi: CudaKernelAbi,
        code: String,
        blocks: u32,
        shared_bytes: u32,
    ) -> Result<CudaKernelArtifact, Error> {
        let launch = CudaKernelLaunchDimensions::new([blocks, 1, 1], [self.threads, 1, 1], shared_bytes)?;
        Ok(CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            code.into_bytes(),
            "ryft_cutile_kernel",
            self.architecture,
            launch,
            abi,
        )?)
    }
}

/// Equal-size shared tiles followed by one ready and one reuse barrier per slot.
#[derive(Copy, Clone)]
pub struct Ring {
    /// Number of independent tile lifetimes.
    slots: u32,

    /// Shared-memory stride, including every transfer into this slot.
    bytes: u32,
}

impl Ring {
    /// Reserves `slots` equally sized tiles of `bytes` bytes each, followed by the barrier arrays. The generator
    /// must provide a 16-byte aligned base, at least one initializing thread per slot, and sufficient shared storage
    /// for the complete entry.
    ///
    /// # Panics
    ///
    /// Panics for zero slots, a zero or unaligned tile size, or a total size over the `sm_100a` limit of 227 KiB.
    pub fn new(slots: u32, bytes: u32) -> Self {
        assert!(slots > 0 && bytes > 0 && bytes.is_multiple_of(16));
        assert!(slots as u64 * (bytes as u64 + 16) <= 227 * 1024);
        Self { slots, bytes }
    }

    /// Start of the producer's completion barriers.
    pub fn ready(self) -> u32 {
        self.slots * self.bytes
    }

    /// Start of the consumers' completion barriers.
    pub fn done(self) -> u32 {
        self.ready() + 8 * self.slots
    }

    /// First available shared byte after both barrier arrays.
    pub fn end(self) -> u32 {
        self.done() + 8 * self.slots
    }

    /// Emits initialization of both barriers for each slot. The caller sets `ready` to the first barrier and
    /// supplies an `ALLOCATE` label followed by a block synchronization, as in [`TensorMemory::allocate`].
    pub fn initialize(self, code: &mut String) {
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

    /// At `COPY`, waits on `done` for the previous reader only on slot reuse. At `LOAD`, computes the destination
    /// from `base` and the slot's ready barrier from `ready`, leaving them in `dst` and `tmp` for [`Self::transfer`].
    pub fn acquire(self, code: &mut String) {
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

    /// Emits a transfer of equal-size tiles into the acquired slot. After accounting for the whole slot once,
    /// emits `coordinates` and one asynchronous copy per `(map, x, y)` register triple, fastest coordinate first.
    /// The caller must ensure the tensor maps describe the corresponding tile sizes.
    ///
    /// # Panics
    ///
    /// Panics if the slot cannot be divided into `N` non-empty, 16-byte aligned tiles.
    pub fn transfer<const N: usize>(self, code: &mut String, coordinates: &str, tiles: [(&str, &str, &str); N]) {
        assert!(N > 0 && N <= self.bytes as usize / 16);
        let bytes = self.bytes / N as u32;
        assert!(bytes.is_multiple_of(16) && bytes * N as u32 == self.bytes);
        writeln!(code, "mbarrier.arrive.expect_tx.shared::cta.b64 _, [tmp], {};", self.bytes).unwrap();
        code.push_str(coordinates);
        for (index, (map, x, y)) in tiles.into_iter().enumerate() {
            if index != 0 {
                writeln!(code, "add.u32 dst, dst, {bytes};").unwrap();
            }
            writeln!(
                code,
                "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes \
                 [dst], [{map}, {{{x}, {y}}}], [tmp];"
            )
            .unwrap();
        }
    }
}

/// Emits a `WAIT_LOAD` loop that waits on the `ready` barrier for the current `slot` and `phase`.
pub fn wait(code: &mut String) {
    writeln!(
        code,
        "mad.lo.u32 tmp, slot, 8, ready;
         WAIT_LOAD:
         mbarrier.try_wait.parity.shared::cta.b64 complete, [tmp], phase;
         @!complete bra WAIT_LOAD;"
    )
    .unwrap();
}

/// Acknowledges the current `slot` in the array at `barrier` once all lanes in the warp have finished their reads.
/// The caller sets the `leader` predicate for exactly one lane per warp.
pub fn release(code: &mut String, barrier: &str) {
    writeln!(
        code,
        "bar.warp.sync 0xffffffff;
         mad.lo.u32 tmp, slot, 8, {barrier};
         @leader mbarrier.arrive.shared::cta.b64 _, [tmp];"
    )
    .unwrap();
}

/// Advances a warp's `slot`, toggling `phase` after `count` slots. The absolute `step` continues across outputs.
/// Initialize all three registers to zero before entering the loop.
///
/// # Panics
///
/// Panics if `count` is zero.
pub fn advance(code: &mut String, count: u32) {
    assert!(count > 0);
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

/// Emits a warp matrix product of a row-major fragment and a column-major fragment. Each lane supplies two
/// packed registers per operand. The first eight rows of `left` are repeated to fill a 16-row tile. The four
/// `F32` destination registers use the `result` prefix followed by 0 through 3. When `accumulate` is false the
/// product starts from zero.
///
/// # Panics
///
/// Panics unless `element` is `BF16` or `F16`.
pub fn multiply_half(
    code: &mut String,
    left: [&str; 2],
    right: [&str; 2],
    result: &str,
    accumulate: bool,
    element: DataType,
) {
    assert!(matches!(element, DataType::BF16 | DataType::F16));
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
        "mma.sync.aligned.m16n8k16.row.col.f32.{element}.{element}.f32 \
         {destination}, {{{a}, {a}, {b}, {b}}}, {{{c}, {d}}}, {destination};"
    )
    .unwrap();
}

/// A block's tensor-memory allocation for [`Warps::MATRIX`] on `sm_100a`. One issuer warp holds the allocation
/// across persistent iterations. The generator sets `issuer` on all lanes of that warp and reserves a shared
/// word at `allocation` to hold the returned tensor-memory address.
pub struct TensorMemory(u32);

impl TensorMemory {
    /// Rounds the requested column count up to a power of two. Three 128-column results occupy 512 columns.
    ///
    /// # Panics
    ///
    /// Panics if `columns` is outside `32..=512`.
    pub fn new(columns: u32) -> Self {
        assert!((32..=512).contains(&columns));
        Self(columns.next_power_of_two())
    }

    /// Emits the `ALLOCATE` and `START` labels. All issuer lanes participate, then all warps synchronize and
    /// load the tensor-memory address into `tm`.
    pub fn allocate(&self, code: &mut String) {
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

    /// Closes the entry. At `FINISH` all warps synchronize before the issuer releases `tm`. The caller must
    /// complete all outstanding operations before reaching this point. All warps return at `EXIT`.
    pub fn deallocate(&self, code: &mut String) {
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

    /// Issues eight `tcgen05.mma` operations for a 128-wide contraction into `product`. The issuing lane supplies
    /// `descriptor`, the `lhs` and `rhs` shared-memory descriptors for 128-byte swizzled 16-bit inputs and an
    /// initially false `accumulate` predicate. The sequence advances both descriptors and leaves `accumulate` true.
    pub fn multiply(&self, code: &mut String) {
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
    fn test_warps_compute() {
        for (major, minor) in [(10, 0), (12, 0), (12, 1)] {
            let target = Target::new(major, minor).unwrap();
            let warps = Warps::compute(32, target).unwrap();
            assert_eq!(warps.architecture, target.architecture());
            assert_eq!(warps.threads, 1024);
        }

        for count in [0, 33] {
            assert!(matches!(
                Warps::compute(count, Target::new(10, 0).unwrap()),
                Err(Error::Invalid { message }) if message == "expected 1 to 32 compute warps per block",
            ));
        }
        assert!(matches!(
            Warps::compute(1, Target::new(9, 0).unwrap()),
            Err(Error::Invalid { message }) if message == "compute warps require `sm_100`, `sm_120` or `sm_121`",
        ));
    }

    #[test]
    fn test_warps_entry() {
        let code = Warps::MATRIX.entry(&[("a", 1), ("b", 0)], &["tile"]);
        let signature = code.split_once("ryft_cutile_kernel(").unwrap().1.split_once(')').unwrap().0;
        assert_eq!(
            signature,
            indoc! {"
                .param .u64 a,
                .param .u32 a0,
                .param .u32 a1,
                .param .u64 b,
                .param .u64 tile, .param .u32 first_program"
            },
        );
    }

    #[test]
    fn test_warps_artifact() {
        let abi = CudaKernelAbi::new("cutile_python_v2", 2, vec![]).unwrap();
        for (warps, target, threads) in
            [(Warps::MATRIX, "sm_100a", 192), (Warps::compute(2, Target::new(12, 1).unwrap()).unwrap(), "sm_121", 64)]
        {
            let mut code = warps.entry(&[], &[]);
            code.push_str("\nret;\n}");
            assert_eq!(code.lines().nth(1).unwrap().trim(), format!(".target {target}"));
            assert_eq!(code.lines().nth(5).unwrap().trim(), format!(".reqntid {threads}, 1, 1"));
            let artifact = warps.artifact(abi.clone(), code, 3, 1024).unwrap();
            assert_eq!(artifact.target_architecture(), target);
            assert_eq!(
                artifact.launch_dimensions(),
                CudaKernelLaunchDimensions::new([3, 1, 1], [threads, 1, 1], 1024).unwrap(),
            );
        }
    }

    #[test]
    fn test_ring_new() {
        let ring = Ring::new(3, 65_536);
        assert_eq!((ring.ready(), ring.done(), ring.end()), (196_608, 196_632, 196_656));
    }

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

    #[test]
    fn test_multiply_half() {
        for element in [DataType::BF16, DataType::F16] {
            let mut code = String::new();
            multiply_half(&mut code, ["a", "b"], ["c", "d"], "p", true, element);
            assert_eq!(
                code,
                format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.{element}.{element}.f32 \
                     {{p0, p1, p2, p3}}, {{a, a, b, b}}, {{c, d}}, {{p0, p1, p2, p3}};\n"
                ),
            );
        }
    }

    #[test]
    fn test_tensor_memory_new() {
        assert_eq!(TensorMemory::new(32).0, 32);
        assert_eq!(TensorMemory::new(384).0, 512);
    }
}
