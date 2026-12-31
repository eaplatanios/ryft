//! Shared inputs for one or two row groups issuing a projection and an update.
//!
//! A visit uses two matrices. Number their copies 2i and 2i + 1. The matrix issuer projects both groups at visit zero.
//! It then interleaves the two updates of visit i with the two projections of visit i + 1. The last update pair has no
//! following projection. Three slots let the producer stage either input while the issuer holds two. A release is a
//! tensor core completion, not just the issue of the last instruction.

use std::iter::repeat_n;

use ryft_core::InstructionId;
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith;
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::nvvm::CtaGroupKind;

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::memory::TmaLoad;
use crate::kernels::gpu::lowering::module::TmaWindow;
use crate::kernels::gpu::lowering::pipeline::{MATRIX_ALIGNMENT, MatrixCopy, Pipeline};
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, Reference, append};
use crate::kernels::gpu::scheduling::single_block::MATRIX_ROWS;
use crate::kernels::gpu::synchronization::SynchronizationError;

/// One complete read-only operand, with a dedicated shared panel per row group. The panels remain resident until the
/// final projection read of this program has completed.
pub(super) struct Invariant<'a, 'c, 't> {
    /// Tensor map and transfer shape for the invariant input.
    matrix: MatrixCopy,

    /// Read-only reference to the input window for this program.
    window: &'a Reference<'c, 't>,

    /// Base of the shared panels, in bytes.
    address: KernelValue<'c, 't>,

    /// Number of elements staged per row.
    channels: usize,
}

impl<'a, 'c, 't> Invariant<'a, 'c, 't> {
    /// Binds the input window and its shared panels for the lifetime of the copy loop.
    pub(super) fn new(
        matrix: MatrixCopy,
        window: &'a Reference<'c, 't>,
        address: KernelValue<'c, 't>,
        channels: usize,
    ) -> Self {
        Self { matrix, window, address, channels }
    }
}

/// Independently issued matrix slots, each with a ready and a release barrier.
#[derive(Copy, Clone)]
pub(super) struct PairedRing<'a> {
    /// Verified transfers for the projection and update inputs.
    copies: &'a Pipeline,

    /// Aligned byte distance between adjacent slots.
    stride: usize,

    /// Number of row groups that consume each slot.
    groups: usize,

    /// Number of transfers that can be in flight.
    slots: usize,

    /// Whether the issuer also copies invariant panels.
    staged: bool,
}

impl<'a> PairedRing<'a> {
    /// The product matcher determines which input is the projection and which is the update, in that order.
    pub(super) fn new(copies: &'a Pipeline, groups: usize, staged: bool) -> Option<Self> {
        let [first, second] = copies.loads() else { return None };
        let slots = copies.stages();
        let stride = first.bytes().max(second.bytes()).checked_next_multiple_of(MATRIX_ALIGNMENT)?;
        stride.checked_mul(slots)?;

        if !matches!(groups, 1 | 2) {
            return None;
        }

        if slots < 2
            || copies.range().len() > u32::MAX as usize / 2
            || copies.tables().next().is_some()
            || !copies.stores().is_empty()
            || copies.shares_tiles()
            || stride == 0
            || stride >= 1 << 20
        {
            return None;
        }

        for load in [first, second] {
            let matrix = load.matrix()?;
            if load.bytes() == 0
                || !load.is_direct()
                || !matches!(matrix.window(), TmaWindow::Swizzled(_))
                || matrix.bytes() != load.bytes()
            {
                return None;
            }
        }

        Some(Self { copies, stride, groups, slots, staged })
    }

    /// Returns the shared bytes required for all input slots.
    pub(super) fn bytes(&self) -> usize {
        self.slots * self.stride
    }

    /// Returns one arrival for each ready, release and optional invariant barrier.
    pub(super) fn arrivals(&self) -> impl Iterator<Item = usize> {
        repeat_n(1, 2 * self.slots + if self.staged { self.groups } else { 0 })
    }
}

/// The body of each loop is emitted once. The initial pair and the final drain have separate sites.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Site {
    /// Wait for an earlier local transfer before refilling a slot. The flag selects the update input.
    Refill(bool, usize),

    /// Wait for a previous owner across grid claims, using the given slot count.
    Replace(bool, usize),

    /// Wait for the last projection that reads the previous invariant panel.
    RetireInvariant,

    /// Issue a projection or update transfer, with `true` selecting the update.
    Copy(bool),

    /// Stage the invariant panel for the given group.
    Stage(usize),

    /// Wait for the invariant panel of the given group.
    Ready(usize),

    /// Request the next grid program after issuing the inputs.
    Claim,

    /// Wait for a final release at the given distance from the end of the loop.
    Drain(usize),

    /// Acquire a projection or update slot before its first matrix read.
    Acquire(bool),

    /// Read the selected input for the given group.
    Read(bool, usize),

    /// Reuse an acquired input in the next group.
    Reuse(bool),

    /// Release the input after the last reader.
    Release(bool),
}

/// Copy and matrix sites that must agree on the owner of each generation of an input slot.
struct Trace<T> {
    /// Number of row groups that must read each input.
    groups: usize,

    /// Number of independently reusable input slots.
    slots: usize,

    /// Whether to check the lifetime of invariant panels.
    staged: bool,

    /// Whether a later program may inherit pending slot releases.
    continuous: bool,

    /// Transfer and release sites emitted by the copy warp.
    producer: Vec<Site>,

    /// Initial, current and next visit values, once the loop has been emitted.
    visits: Option<[T; 3]>,

    /// Matrix issue sites paired with the visit that owns each read.
    issuer: Vec<(Site, T)>,
}

impl<T: Copy + PartialEq> Trace<T> {
    /// The issuer acquires and releases inputs in the same order as the copies. The two groups can hold adjacent inputs
    /// at the same time. Hence even the earlier input is released before another copy needs the slot at least two steps
    /// later. Replacing step n waits for n with parity (n / slots) % 2. Neither barrier can advance twice before its
    /// waiter since that would require the other barrier to advance. Every generation is retired either by its
    /// replacement or by the drain of the last occupied slots.
    fn verify(&self) -> Result<(), &'static str> {
        let refill = if self.continuous { Site::Replace } else { Site::Refill };
        let mut issue = vec![refill(false, self.slots), Site::Copy(false)];
        if self.continuous {
            if !self.staged {
                return Err("continuous copies require a staged invariant input");
            }
            if self.slots > 2 {
                issue.push(Site::RetireInvariant);
            }
        }

        if self.staged {
            issue.extend((0..self.groups).map(Site::Stage));
        }

        issue.extend([refill(true, self.slots), Site::Copy(true), Site::Claim]);

        if !self.continuous {
            issue.extend((1..=self.slots).rev().map(Site::Drain));
        }

        if self.slots < 2 || self.producer != issue {
            return Err("each input replacement must acquire its last reader and respect the selected drain");
        }

        let Some([zero, visit, next]) = self.visits else {
            return Err("missing loop counters for paired matrix inputs");
        };

        if zero == visit || zero == next || visit == next {
            return Err("the entry, current and following visits require distinct counter values");
        }

        // Each non-empty program stages one generation of each invariant panel. The issuer uses that panel until the
        // last projection, whose slot release the producer acquires before replacing the panels. Empty programs advance
        // neither ring.
        if !matches!(self.groups, 1 | 2) {
            return Err("the input ring supports one or two row groups");
        }

        let mut initial = vec![(Site::Acquire(false), zero)];
        for group in 0..self.groups {
            if self.staged {
                initial.push((Site::Ready(group), zero));
            }

            initial.push((Site::Read(false, group), zero));
        }

        initial.push((Site::Release(false), zero));

        let Some(body) = self.issuer.strip_prefix(initial.as_slice()) else {
            return Err("each initial projection must acquire its inputs before releasing the first slot");
        };

        if self.groups == 1 {
            return if body
                == [
                    (Site::Acquire(true), visit),
                    (Site::Read(true, 0), visit),
                    (Site::Release(true), visit),
                    (Site::Acquire(false), next),
                    (Site::Read(false, 0), next),
                    (Site::Release(false), next),
                ] {
                Ok(())
            } else {
                Err("a single group must release each input after its only read")
            };
        }

        if body
            != [
                (Site::Acquire(true), visit),
                (Site::Read(true, 0), visit),
                (Site::Acquire(false), next),
                (Site::Read(false, 0), next),
                (Site::Read(true, 1), visit),
                (Site::Release(true), visit),
                (Site::Reuse(false), next),
                (Site::Read(false, 1), next),
                (Site::Release(false), next),
            ]
        {
            return Err("interleaved products must retain each input through the second row group");
        }

        Ok(())
    }
}

/// Per-emission bindings of the verified ring. The count is in visits and the shared bases are byte addresses.
pub(super) struct PairedRingRun<'a, 'c, 't> {
    /// Loop instruction used to report synchronization failures.
    instruction: InstructionId,

    /// Transfer layout and slot ownership established during planning.
    ring: PairedRing<'a>,

    /// Values available to the loop when addressing the input tiles.
    captures: &'a [Option<Lowered<'c, 't>>],

    /// First iteration of the current program.
    start: KernelValue<'c, 't>,

    /// Number of visits in the current program.
    count: KernelValue<'c, 't>,

    /// Shared byte address of the first input slot.
    shared: KernelValue<'c, 't>,

    /// Base address of the ready and release barriers.
    barriers: KernelValue<'c, 't>,

    /// Actual copy and issue sites, checked after emission.
    trace: Trace<KernelValue<'c, 't>>,
}

impl<'a, 'c, 't> PairedRingRun<'a, 'c, 't> {
    /// Binds a planned ring to its loop values, allocation and barrier storage.
    pub(super) fn new(
        instruction: InstructionId,
        ring: &PairedRing<'a>,
        captures: &'a [Option<Lowered<'c, 't>>],
        start: KernelValue<'c, 't>,
        count: KernelValue<'c, 't>,
        shared: KernelValue<'c, 't>,
        barriers: KernelValue<'c, 't>,
    ) -> Self {
        Self {
            instruction,
            ring: *ring,
            captures,
            start,
            count,
            shared,
            barriers,
            trace: Trace {
                groups: ring.groups,
                slots: ring.slots,
                staged: ring.staged,
                continuous: false,
                producer: Vec::new(),
                visits: None,
                issuer: Vec::new(),
            },
        }
    }

    /// Bind the actual SSA values used in the guards and in the matrix issue loop.
    pub(super) fn visits(
        &mut self,
        zero: KernelValue<'c, 't>,
        visit: KernelValue<'c, 't>,
        next: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        if self.trace.visits.replace([zero, visit, next]).is_some() {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "one input ring cannot serve several matrix loops",
            }
            .into());
        }
        Ok(())
    }

    /// Mark the last product instruction in a row group that reads this input.
    pub(super) fn used(&mut self, iteration: KernelValue<'c, 't>, update: bool, group: usize) -> Result<(), Error> {
        if group >= self.ring.groups {
            return Err(SynchronizationError::Barrier {
                instruction: self.instruction,
                reason: "a paired matrix input must be consumed by one of the two row groups",
            }
            .into());
        }
        self.trace.issuer.push((Site::Read(update, group), iteration));
        Ok(())
    }

    /// Reports a mismatch between issued reads and staged inputs at the owning loop.
    pub(super) fn verify(&self) -> Result<(), Error> {
        self.trace
            .verify()
            .map_err(|reason| SynchronizationError::Barrier { instruction: self.instruction, reason }.into())
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// After the failed claim, every slot has exactly one last generation or is still unused.
    pub(super) fn drain_paired_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: KernelValue<'c, 't>,
        slots: usize,
        visits: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let end = self.input_step(block, visits, false)?;
        for distance in (1..=slots).rev() {
            self.await_previous_input(block, barriers, slots, end, distance)?;
        }
        Ok(())
    }

    /// Waits for the invariant panel of the selected row group before reading it.
    pub(super) fn acquire_invariant(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut PairedRingRun<'_, 'c, 't>,
        group: usize,
        zero: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let barrier = self.invariant_barrier(block, run, group)?;
        let phase = self.progress.map_or(zero, |progress| progress.active());
        self.await_transfer(block, barrier, phase)?;
        run.trace.issuer.push((Site::Ready(group), zero));
        Ok(())
    }

    /// Issues copies in ring order and waits for prior readers before reusing each slot.
    pub(super) fn copy_paired_inputs(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut PairedRingRun<'_, 'c, 't>,
        invariant: Option<Invariant<'_, 'c, 't>>,
    ) -> Result<(), Error> {
        let slots = run.ring.slots;
        run.trace.continuous = self.progress.is_some_and(|progress| progress.continuous());
        self.product_iterations(block, run.count, &[], |this, body, iteration, _| {
            let ordinal = append(body, arith::index_castui(iteration, this.mlir_context.index_type(), this.location)?)?;
            let index = append(body, arith::addi(run.start, ordinal, this.location)?)?;
            for (input, load) in run.ring.copies.loads().iter().enumerate() {
                let local = this.input_step(body, iteration, input == 1)?;
                let step = this.input_position(body, run, local)?;
                let carry = |position: usize| run.captures[position].as_ref().unwrap();
                let starts = this.pipeline_starts(body, load, carry, index, &[])?;
                let slot = this.product_slot(body, run.shared, step, run.ring.slots, run.ring.stride)?;
                let destination = this.shared_pointer_at(body, slot)?;
                let ready = this.input_barrier(body, run, step, false)?;
                let bytes = this.integer(body, 32, load.bytes() as u64)?;
                if run.trace.continuous {
                    this.await_previous_input(body, run.barriers, slots, step, slots)?;
                    run.trace.producer.push(Site::Replace(input == 1, slots));
                } else {
                    this.await_input_release(body, run, Some(input == 1), local, slots)?;
                }

                this.expect_transfer(body, ready, bytes)?;

                let mode = TmaLoad::Matrix(CtaGroupKind::Cta1);

                this.copy_matrix(body, load.matrix().unwrap(), &starts, destination, ready, mode)?;

                run.trace.producer.push(Site::Copy(input == 1));

                if input == 0
                    && let Some(panel) = &invariant
                {
                    let zero = this.integer(body, 32, 0)?;
                    let first =
                        append(body, arith::cmpi(iteration, zero, IntegerComparisonPredicate::Equal, this.location)?)?;
                    this.when_active(body, first, |this, body| {
                        // The final projection was two steps earlier, even across empty programs. With two slots we
                        // already acquired its release before this first copy.
                        if run.trace.continuous && slots > 2 {
                            this.await_previous_input(body, run.barriers, slots, step, 2)?;
                            run.trace.producer.push(Site::RetireInvariant);
                        }

                        let span = MATRIX_ROWS * panel.channels * 2;
                        let bytes = this.integer(body, 32, span as u64)?;
                        for group in 0..run.ring.groups {
                            let barrier = this.invariant_barrier(body, run, group)?;
                            let address = this.add_offset(body, panel.address, group * span)?;
                            let destination = this.shared_pointer_at(body, address)?;
                            this.expect_transfer(body, barrier, bytes)?;
                            this.copy_packed_input(body, panel.matrix, panel.window, group, destination, barrier)?;
                            run.trace.producer.push(Site::Stage(group));
                        }

                        Ok(())
                    })?;
                }
            }

            Ok(Vec::new())
        })?;

        self.claim_next_program(block)?;
        run.trace.producer.push(Site::Claim);
        if run.trace.continuous {
            return Ok(());
        }

        let end = self.input_step(block, run.count, false)?;
        for distance in (1..=run.ring.slots).rev() {
            self.await_input_release(block, run, None, end, distance)?;
        }

        Ok(())
    }

    /// Acquires the next projection or update input before the matrix warp reads it.
    pub(super) fn paired_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut PairedRingRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
        update: bool,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let local = self.input_step(block, iteration, update)?;
        let step = self.input_position(block, run, local)?;
        let ready = self.input_barrier(block, run, step, false)?;
        let phase = self.product_phase(block, step, run.ring.slots)?;
        self.await_transfer(block, ready, phase)?;
        run.trace.issuer.push((Site::Acquire(update), iteration));
        self.product_slot(block, run.shared, step, run.ring.slots, run.ring.stride)
    }

    /// Returns the shared address of the input slot for the selected step.
    pub(super) fn paired_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut PairedRingRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
        update: bool,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let local = self.input_step(block, iteration, update)?;
        let step = self.input_position(block, run, local)?;
        run.trace.issuer.push((Site::Reuse(update), iteration));
        self.product_slot(block, run.shared, step, run.ring.slots, run.ring.stride)
    }

    /// Releases the input slot after the matrix warp has finished reading it.
    pub(super) fn release_paired_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut PairedRingRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
        update: bool,
    ) -> Result<(), Error> {
        let local = self.input_step(block, iteration, update)?;
        let step = self.input_position(block, run, local)?;
        let release = self.input_barrier(block, run, step, true)?;
        self.commit_product(block, release)?;
        run.trace.issuer.push((Site::Release(update), iteration));
        Ok(())
    }

    /// The refill and drain guards only count steps issued by this program.
    fn input_step(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        iteration: KernelValue<'c, 't>,
        update: bool,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let step = append(block, arith::addi(iteration, iteration, self.location)?)?;
        if !update {
            return Ok(step);
        }
        let one = self.integer(block, 32, 1)?;
        append(block, arith::addi(step, one, self.location)?)
    }

    /// Releases may remain pending across claims. Each slot retains its barrier phase. Both the address and the parity
    /// repeat after twice the slot count in steps. The carried visit count advances by two steps per visit, including
    /// across short programs.
    fn input_position(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &PairedRingRun<'_, 'c, 't>,
        step: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let Some(progress) = self.progress else { return Ok(step) };
        let offset = append(block, arith::addi(progress.visits(), progress.visits(), self.location)?)?;

        // The ring holds at most MAXIMUM_COPY_GROUPS slots. Only a near-limit visit bound could overflow when adding
        // the carried offset to the local unsigned step.
        let period = 2 * run.ring.slots;
        let step = if run.ring.copies.range().len() > u32::MAX as usize / 2 - 2 * period {
            let modulus = self.integer(block, 32, period as u64)?;
            append(block, arith::remui(step, modulus, self.location)?)?
        } else {
            step
        };

        append(block, arith::addi(offset, step, self.location)?)
    }

    /// Returns the ready or release barrier for the slot that owns this step.
    fn input_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &PairedRingRun<'_, 'c, 't>,
        step: KernelValue<'c, 't>,
        release: bool,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let mut address = self.product_slot(block, run.barriers, step, run.ring.slots, 8)?;
        if release {
            let displacement = self.integer(block, 32, (run.ring.slots * 8) as u64)?;
            address = append(block, arith::addi(address, displacement, self.location)?)?;
        }
        self.shared_pointer_at(block, address)
    }

    /// Await the exact generation being replaced, or the final generation during the drain.
    fn await_input_release(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut PairedRingRun<'_, 'c, 't>,
        refill: Option<bool>,
        end: KernelValue<'c, 't>,
        distance: usize,
    ) -> Result<(), Error> {
        let site = refill.map_or(Site::Drain(distance), |update| Site::Refill(update, distance));
        run.trace.producer.push(site);
        let previous = self.integer(block, 32, distance as u64)?;
        let at_least = IntegerComparisonPredicate::UnsignedGreaterThanOrEqual;
        let occupied = append(block, arith::cmpi(end, previous, at_least, self.location)?)?;
        self.when(block, occupied, |body| {
            let step = append(body, arith::subi(end, previous, self.location)?)?;
            let step = self.input_position(body, run, step)?;
            let release = self.input_barrier(body, run, step, true)?;
            let phase = self.product_phase(body, step, run.ring.slots)?;
            self.await_transfer(body, release, phase)
        })
    }

    /// Look back at most one rotation, adding two rotations to preserve parity without underflow. An unused slot has
    /// initial phase zero, so its parity-one wait succeeds.
    fn await_previous_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: KernelValue<'c, 't>,
        slots: usize,
        end: KernelValue<'c, 't>,
        distance: usize,
    ) -> Result<(), Error> {
        let step = self.add_offset(block, end, 2 * slots - distance)?;
        let releases = self.add_offset(block, barriers, slots * 8)?;
        let address = self.product_slot(block, releases, step, slots, 8)?;
        let release = self.shared_pointer_at(block, address)?;
        let phase = self.product_phase(block, step, slots)?;
        self.await_transfer(block, release, phase)
    }

    /// Dedicated barriers for invariant inputs follow all ready and release slots of the ring.
    fn invariant_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &PairedRingRun<'_, 'c, 't>,
        group: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let slot = 2 * run.ring.slots + group;
        let address = self.add_offset(block, run.barriers, slot * 8)?;
        self.shared_pointer_at(block, address)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::replace;

    use super::*;

    /// Constructs a complete transfer trace for the verifier tests.
    fn inputs() -> Trace<usize> {
        Trace {
            groups: 2,
            slots: 3,
            staged: false,
            continuous: false,
            producer: vec![
                Site::Refill(false, 3),
                Site::Copy(false),
                Site::Refill(true, 3),
                Site::Copy(true),
                Site::Claim,
                Site::Drain(3),
                Site::Drain(2),
                Site::Drain(1),
            ],
            visits: Some([0, 1, 2]),
            issuer: vec![
                (Site::Acquire(false), 0),
                (Site::Read(false, 0), 0),
                (Site::Read(false, 1), 0),
                (Site::Release(false), 0),
                (Site::Acquire(true), 1),
                (Site::Read(true, 0), 1),
                (Site::Acquire(false), 2),
                (Site::Read(false, 0), 2),
                (Site::Read(true, 1), 1),
                (Site::Release(true), 1),
                (Site::Reuse(false), 2),
                (Site::Read(false, 1), 2),
                (Site::Release(false), 2),
            ],
        }
    }

    #[test]
    fn test_trace_verify_invariant() {
        let mut trace = inputs();
        trace.staged = true;
        assert!(trace.verify().is_err());
        trace.producer.splice(2..2, [Site::Stage(0), Site::Stage(1)]);
        assert!(trace.verify().is_err());
        trace.issuer.insert(1, (Site::Ready(0), 0));
        trace.issuer.insert(3, (Site::Ready(1), 0));
        trace.verify().unwrap();

        trace.issuer.swap(3, 4);
        assert!(trace.verify().is_err());
        trace.issuer.swap(3, 4);
        trace.producer.swap(2, 3);
        assert!(trace.verify().is_err());
        trace.producer.swap(2, 3);
        trace.issuer.insert(6, (Site::Ready(0), 1));
        assert!(trace.verify().is_err());
    }

    #[test]
    fn test_trace_verify_continuous_inputs() {
        let mut trace = inputs();
        trace.continuous = true;
        trace.producer = vec![
            Site::Replace(false, 3),
            Site::Copy(false),
            Site::RetireInvariant,
            Site::Stage(0),
            Site::Stage(1),
            Site::Replace(true, 3),
            Site::Copy(true),
            Site::Claim,
        ];
        assert!(trace.verify().is_err());
        trace.staged = true;
        trace.issuer.insert(1, (Site::Ready(0), 0));
        trace.issuer.insert(3, (Site::Ready(1), 0));
        trace.verify().unwrap();
        for site in 0..trace.producer.len() {
            let removed = trace.producer.remove(site);
            assert!(trace.verify().is_err());
            trace.producer.insert(site, removed);
        }
        trace.producer.swap(2, 3);
        assert!(trace.verify().is_err());
    }

    #[test]
    fn test_trace_verify() {
        let good = inputs();
        good.verify().unwrap();
        for index in 0..good.issuer.len() {
            let mut bad = inputs();
            bad.issuer.remove(index);
            assert!(bad.verify().is_err());
            let mut bad = inputs();
            bad.issuer[index].1 = (bad.issuer[index].1 + 1) % 3;
            assert!(bad.verify().is_err());
        }

        let mut bad = inputs();
        bad.issuer.swap(8, 9);
        assert!(bad.verify().is_err());
        let mut bad = inputs();
        bad.visits = Some([0, 1, 1]);
        assert!(bad.verify().is_err());
        for index in 0..good.producer.len() {
            let mut bad = inputs();
            bad.producer.remove(index);
            assert!(bad.verify().is_err());
        }
    }

    #[test]
    fn test_trace_continuous_input_generations() {
        for slots in 2i32..=8 {
            let mixed = [0, 1, 0, 2, slots - 1, 1, 2 * slots + 1, 0, 0, 1, 0];
            for counts in [&mixed[..], &[1; 19], &[0, 0], &[1, 0]] {
                // Negative steps denote untouched slots. Waiting on parity one succeeds at phase zero.
                let mut held = (-slots..0).collect::<Vec<_>>();
                let mut projection = None;
                let (mut visits, mut total) = (0, 0);
                let position = |step: i32| (step % slots, step / slots % 2);
                let absolute = |step: i32| (step.rem_euclid(slots), step.div_euclid(slots).rem_euclid(2));
                for &count in counts {
                    for local in 0..2 * count {
                        let step = 2 * visits + local;
                        let (slot, phase) = position(step);
                        assert_eq!((slot, phase), absolute(total));
                        assert_eq!((slot, phase ^ 1), absolute(total - slots));
                        let previous = replace(&mut held[slot as usize], total);
                        assert_eq!(previous, total - slots);

                        // Site::Stage the invariant after the first projection copy. Two slots already acquired the
                        // previous projection through the ordinary replacement wait.
                        if local == 0 {
                            let released = if slots == 2 {
                                previous
                            } else {
                                let prior = position(step + 2 * slots - 2);
                                assert_eq!(prior, absolute(total - 2));
                                held[prior.0 as usize]
                            };
                            assert_eq!(projection, (released >= 0).then_some(released));
                        }
                        if local % 2 == 0 {
                            projection = Some(total);
                        }
                        total += 1;
                    }
                    visits = (visits + count) % (2 * slots);
                    assert_eq!(visits, total / 2 % (2 * slots));
                }

                // Only the failed claim drains the last generation of every slot.
                for distance in (1..=slots).rev() {
                    let last = position(2 * visits + 2 * slots - distance);
                    assert_eq!(last, absolute(total - distance));
                    assert_eq!(held[last.0 as usize], total - distance);
                }
            }
        }
    }

    #[test]
    fn test_trace_input_generations() {
        for slots in 2..=8 {
            for groups in 1..=2 {
                for count in 0..=4 * slots + 1 {
                    check_generations(slots, groups, false, &[count]);
                }
            }
        }
    }

    #[test]
    fn test_trace_input_progress() {
        for slots in 2..=8 {
            for groups in 1..=2 {
                for staged in [false, true] {
                    // Empty programs between short tiles, a phase wrap, and a final empty claim.
                    let counts = [0, 1, 0, 2, slots - 1, 1, 2 * slots + 1, 0, 0, 1, 0];
                    check_generations(slots, groups, staged, &counts);
                    check_generations(slots, groups, staged, &[1; 19]);
                }
            }
        }
    }

    /// Checks that each simulated reader sees the intended generation before a slot is reused.
    fn check_generations(slots: usize, groups: usize, staged: bool, counts: &[usize]) {
        // Let the producer run as far ahead as possible. Track each generation independently of the parity bit seen by
        // the waiter. A release permits exactly one refill.
        let mut trace = inputs();
        trace.slots = slots;
        trace.groups = groups;
        trace.producer = vec![
            Site::Refill(false, slots),
            Site::Copy(false),
            Site::Refill(true, slots),
            Site::Copy(true),
            Site::Claim,
        ];
        trace.producer.extend((1..=slots).rev().map(Site::Drain));
        if groups == 1 {
            trace.issuer = vec![
                (Site::Acquire(false), 0),
                (Site::Read(false, 0), 0),
                (Site::Release(false), 0),
                (Site::Acquire(true), 1),
                (Site::Read(true, 0), 1),
                (Site::Release(true), 1),
                (Site::Acquire(false), 2),
                (Site::Read(false, 0), 2),
                (Site::Release(false), 2),
            ];
        }
        if staged {
            trace.staged = true;
            trace.producer.splice(2..2, (0..groups).map(Site::Stage));
            for group in 0..groups {
                trace.issuer.insert(1 + 2 * group, (Site::Ready(group), 0));
            }
        }
        trace.verify().unwrap();
        let mut occupied = vec![None; slots];
        let mut released = vec![None; slots];
        let mut ready_phase = vec![0; slots];
        let mut release_phase = vec![0; slots];
        let mut invariant_phase = vec![0; groups];
        let (mut visits, mut active, mut total) = (0, 0, 0);
        for &count in counts {
            let position = |local: usize| 2 * visits + local;
            let mut issued = 0;
            for visit in 0..count {
                for &(site, counter) in &trace.issuer {
                    if counter == 0 && visit != 0 || counter == 2 && visit + 1 == count {
                        continue;
                    }
                    while issued < 2 * count && occupied[position(issued) % slots].is_none() {
                        let slot = position(issued) % slots;
                        assert_eq!(slot, (2 * total + issued) % slots);
                        if issued >= slots {
                            let previous = position(issued - slots);
                            assert_eq!(released[slot].take(), Some(previous));
                            assert_eq!(release_phase[slot], previous / slots % 2);
                            release_phase[slot] ^= 1;
                        } else {
                            assert!(released[slot].is_none());
                        }
                        occupied[slot] = Some((position(issued), 0));
                        issued += 1;
                    }

                    let ordinal = visit + usize::from(counter == 2);
                    let step = position(2 * ordinal + usize::from(counter == 1));
                    let slot = step % slots;
                    match site {
                        Site::Acquire(_) => {
                            assert_eq!(occupied[slot], Some((step, 0)));
                            assert_eq!(ready_phase[slot], step / slots % 2);
                            ready_phase[slot] ^= 1;
                        }
                        Site::Ready(group) => {
                            assert_eq!(invariant_phase[group], active);
                            invariant_phase[group] ^= 1;
                        }
                        Site::Read(_, group) => {
                            assert_eq!(occupied[slot], Some((step, group)));
                            occupied[slot] = Some((step, group + 1));
                        }
                        Site::Reuse(_) => assert_eq!(occupied[slot], Some((step, 1))),
                        Site::Release(_) => {
                            assert_eq!(occupied[slot].take(), Some((step, groups)));
                            assert!(released[slot].replace(step).is_none());
                        }
                        _ => unreachable!(),
                    }
                }
            }
            assert_eq!(issued, 2 * count);
            for &site in &trace.producer {
                if let Site::Drain(distance) = site
                    && issued >= distance
                {
                    let step = position(issued - distance);
                    assert_eq!(released[step % slots].take(), Some(step));
                    assert_eq!(release_phase[step % slots], step / slots % 2);
                    release_phase[step % slots] ^= 1;
                }
            }
            assert_eq!(occupied, vec![None; slots]);
            assert_eq!(released, vec![None; slots]);
            assert_eq!(release_phase, ready_phase);
            total += count;
            visits = (visits + count) % (2 * slots);
            active ^= usize::from(count != 0);
        }
    }
}
