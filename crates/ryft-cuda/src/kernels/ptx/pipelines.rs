//! Rings of buffers in shared memory that pass from the role that fills them to the roles that use them.

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::transaction_barriers::{Cursor, TransactionBarriers};
use crate::kernels::ptx::types::{Element, Shared};
use crate::kernels::ptx::values::Pointer;

/// Ring of `SLOTS` equal buffers in shared memory with the barriers that hand each buffer back and forth.
///
/// One role fills the slots in turn while others still use earlier ones. Both sides follow the same steps with their
/// own [`Cursor`], which names the slot and moves on with every wait.
///
/// ```text
///   Role that Fills (from `Cursor::released`)      Roles that Use (from `Cursor::new`)
///   ─────────────────────────────────────────      ───────────────────────────────────
///   next = empty().wait(cursor)                    next = full().wait(cursor)
///   write to buffer(cursor)                        read from buffer(cursor)
///   arrive at full().slot(cursor)       ─────▶     arrive at empty().slot(cursor)
/// ```
///
/// Copies and products can take the place of either arrival, as [`TransactionBarriers`] describes. Before the role that
/// fills the slots ends, it calls [`Self::drain`].
///
/// The picture leaves out two fences. A product needs a [`tensor_fence`](KernelBuilder::tensor_fence) behind the wait
/// for its slot. If ordinary loads or stores come before a copy or product that uses the same slot, the arrival between
/// them needs a [`proxy_fence`](KernelBuilder::proxy_fence) in front.
///
/// The verifier rejects a wrong first cursor, a role that exchanges the barriers, and a missing wait or release.
/// It accepts these mistakes:
///
///   - A slot that belongs to `next` instead of `cursor`.
///   - An arrival in front of the last access to the slot.
///   - A wait for `empty` behind the arrival at `full`.
///   - A missing [`Self::drain`], or one with another cursor than the last.
#[derive(Copy, Clone, Debug)]
pub struct Pipeline<'k, T, const SLOTS: usize> {
    /// First element of slot 0.
    slots: Pointer<'k, Shared, T>,

    /// Number of elements in one slot.
    slot_elements: u32,

    /// Barriers that complete when a slot can be read.
    full: TransactionBarriers<'k, SLOTS>,

    /// Barriers that complete when a slot can be overwritten.
    empty: TransactionBarriers<'k, SLOTS>,
}

impl<'k, T: Element, const SLOTS: usize> Pipeline<'k, T, SLOTS> {
    /// Reserves shared memory for `SLOTS` slots and declares that `empty` releases `full`. See
    /// [`KernelBuilder::shared`] and [`TransactionBarriers::with_release`].
    ///
    /// # Parameters
    ///
    ///   - `k`: Builder of the kernel.
    ///   - `slot_elements`: Number of elements in one slot.
    ///   - `alignment`: Alignment of slot 0 in bytes. The others follow without gaps.
    ///   - `full`: Barriers that complete when a slot can be read.
    ///   - `empty`: Barriers that complete when a slot can be overwritten.
    #[track_caller]
    pub fn new(
        k: KernelBuilder<'k>,
        slot_elements: u32,
        alignment: u32,
        full: TransactionBarriers<'k, SLOTS>,
        empty: TransactionBarriers<'k, SLOTS>,
    ) -> Self {
        let slots = k.shared(SLOTS as u32 * slot_elements, alignment);
        Self { slots, slot_elements, full: full.with_release(empty), empty }
    }

    /// Returns the barriers that complete when a slot can be read.
    pub fn full(self) -> TransactionBarriers<'k, SLOTS> {
        self.full
    }

    /// Returns the barriers that complete when a slot can be overwritten.
    pub fn empty(self) -> TransactionBarriers<'k, SLOTS> {
        self.empty
    }

    /// Returns the buffer in the slot of `cursor`.
    #[track_caller]
    pub fn buffer(self, cursor: Cursor<'k, SLOTS>) -> Pointer<'k, Shared, T> {
        self.slots.offset(cursor.slot() * self.slot_elements)
    }

    /// Waits until every slot is empty. The role that fills the slots calls this function with its last cursor before
    /// it ends, because the shared memory of the block has to exist until the last release has arrived.
    #[track_caller]
    pub fn drain(self, cursor: Cursor<'k, SLOTS>) {
        let mut cursor = cursor;
        for _ in 0..SLOTS {
            cursor = self.empty.wait(cursor);
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{error, program_instructions};
    use crate::kernels::ptx::{Error, KernelSignature, Program, WarpLayout};

    use super::*;

    /// Roles of [`program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Fills the slots.
        Fill,

        /// Uses the slots.
        Use,
    }

    /// Variant of [`program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Variant {
        /// Uses a [`Pipeline`].
        Pipeline,

        /// Uses the memory and the barriers without a [`Pipeline`].
        Parts,

        /// The role that uses the slots starts with the cursor of the other one.
        FirstCursor,

        /// The role that uses the slots exchanges the barriers.
        Barriers,
    }

    /// Returns a program that passes five generations through three slots.
    fn program(variant: Variant) -> Result<Program, Error> {
        let layout = WarpLayout::new().with_role(0..1, Role::Fill).with_role(1..2, Role::Use);
        Program::trace(&KernelSignature::new("pipeline"), &layout, |k| {
            let (full, empty) = (k.transaction_barriers::<3>(32), k.transaction_barriers::<3>(32));
            let pipeline = (variant != Variant::Parts).then(|| Pipeline::new(k, 64, 16, full, empty));
            let (slots, full, empty) = match pipeline {
                Some(pipeline) => (pipeline.slots, pipeline.full(), pipeline.empty()),
                None => (k.shared::<u32>(3 * 64, 16), full.with_release(empty), empty),
            };

            let buffer = |cursor| match pipeline {
                Some(pipeline) => pipeline.buffer(cursor),
                None => slots.offset(cursor.slot() * 64),
            };

            k.initialize_transaction_barriers();
            k.on(Role::Fill, || {
                let state = (k.value(0u32), Cursor::released(k));
                let (_, cursor) = k.repeat(state, |iteration, (round, cursor)| {
                    iteration.exit_when(round.equal(5), (round, cursor));
                    let next = empty.wait(cursor);
                    buffer(cursor).store(round);
                    full.slot(cursor).arrive();
                    (round + 1, next)
                });

                match pipeline {
                    Some(pipeline) => pipeline.drain(cursor),
                    None => _ = empty.wait(empty.wait(empty.wait(cursor))),
                }
            });

            k.on(Role::Use, || {
                let first = if variant == Variant::FirstCursor { Cursor::released(k) } else { Cursor::new(k) };
                let (full, empty) = if variant == Variant::Barriers { (empty, full) } else { (full, empty) };
                k.repeat((k.value(0u32), first), |iteration, (round, cursor)| {
                    iteration.exit_when(round.equal(5), (round, cursor));
                    let next = full.wait(cursor);
                    buffer(cursor).load();
                    empty.slot(cursor).arrive();
                    (round + 1, next)
                });
            });
            Ok(())
        })
    }

    #[test]
    fn test_pipeline() {
        // The verifier needs the release that the constructor declares, because the slots are used repeatedly.
        assert_eq!(program_instructions(program(Variant::Pipeline)), program_instructions(program(Variant::Parts)));

        let (_, role, message) = error(program(Variant::FirstCursor));
        assert_eq!(role.as_deref(), Some("Use"));
        assert_eq!(
            message,
            "the first wait returns before anything has arrived. Start with `Cursor::new`, or promise the order with \
            `assume_ordered` if the role needs nothing the first time",
        );

        assert_eq!(
            error(program(Variant::Barriers)).2,
            "the declared number of arrivals per generation is 32, but the actual number is 64 (32 from role `Fill`, \
            32 from role `Use`)",
        );
    }
}
