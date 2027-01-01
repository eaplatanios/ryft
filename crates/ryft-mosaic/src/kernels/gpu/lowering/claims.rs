//! A single-block product pipeline can request its next program after the final input issue. Its one copy issuer owns
//! the request. Every thread reads the response, including threads with no other work. A block join or a counted
//! acknowledgment protects the next replacement. [Grid lowering](super::module) owns the barrier phases and never
//! queries a failed coordinate.

use ryft_core::{ArrayType, DataType};
use ryft_kernels::KernelSchedule;
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, scf};
use ryft_mlir::{Block, BlockRef, DetachedBlock, Operation, Type, Value};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, Participants, Plan, SharedMemory, append};
use crate::kernels::gpu::scheduling::WarpRole;

impl Plan {
    /// Reserves one fixed response and completion barrier for the lifetime of the grid. Keep the physical locations
    /// already chosen for the product pipeline, including any explicit ring pin.
    pub(super) fn reserve_input_claim(
        &mut self,
        schedule: &KernelSchedule,
        maximum: usize,
        independent: bool,
    ) -> Result<(), Error> {
        if self.entry.pipeline().is_none() || self.launch.blocks_per_cluster() != 1 || self.channel_groups.is_some() {
            return Err(Error::Invalid {
                message: "claiming work after input issue requires an unpartitioned single-block pipeline".into(),
            });
        }

        if self.persistent_workers(schedule).is_some() {
            return Err(Error::Invalid {
                message: "claiming work after input issue requires the full grid of parallel programs".into(),
            });
        }

        if let Some(layout) = &self.warp_layout
            && layout.warps(WarpRole::Copy).is_none_or(|range| range.len() != 1)
        {
            return Err(Error::Invalid { message: "claiming work after input issue requires one copy warp".into() });
        }

        let mut buffers = self.shared_memory.buffers.clone();
        let pins = self.shared_memory.offsets.iter().copied().enumerate().collect::<Vec<_>>();
        let response = buffers.len();
        if independent {
            if !self.entry.pipeline().unwrap().can_progress_independently() {
                return Err(Error::Invalid {
                    message: "independent progress requires one paired loop with a staged invariant operand".into(),
                });
            }

            // Two words for the response, completion and reader acknowledgments, then either one shared release or one
            // per independently reusable output panel.
            let releases = self.entry.pipeline().unwrap().output_panel_releases().unwrap_or(1);
            buffers.push((ArrayType::new_static(DataType::U64, [4 + releases]), 16));
        } else {
            buffers.push(Self::grid_claim_buffer());
        }

        self.shared_memory = SharedMemory::with_pins(buffers, maximum, &[], &pins)?;
        self.grid_claim = Some(response);

        Ok(())
    }
}

/// The response is written once per visit. Track the two MLIR blocks that establish that multiplicity. The issuer
/// branch must be directly in the program and the claim directly in that branch. Placing either in a loop or
/// conditional could omit or repeat a request.
pub(super) struct InputClaim<'c, 't> {
    /// Block that runs one logical program and must contain the issuer branch directly.
    program: BlockRef<'c, 'c, 't>,

    /// Branch that owns the single claim, once the issuer has been selected.
    issuer: Option<BlockRef<'c, 'c, 't>>,

    /// Response buffer and completion barrier until the issuer consumes the request.
    pending: Option<(KernelValue<'c, 't>, KernelValue<'c, 't>)>,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Exposes a single request to the program and checks that the input issuer actually emitted it.
    pub(super) fn with_input_claim(
        &mut self,
        program: &mut DetachedBlock<'c, 't>,
        response: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
        run: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.input_claim.is_some() || self.pair_rank.is_some() || self.deferred_store.is_some() {
            return Err(Error::Invalid { message: "an input claim requires one independent block per program".into() });
        }

        self.input_claim =
            Some(InputClaim { program: program.as_ref(), issuer: None, pending: Some((response, barrier)) });
        let emitted = run(self, program);
        let claim = self.input_claim.take().unwrap();

        emitted?;

        if claim.pending.is_some() {
            return Err(Error::Invalid { message: "the copy issuer did not claim the next program".into() });
        }

        Ok(())
    }

    /// Emits the input copies in the selected copy issuer's branch, including when the trip count is zero.
    pub(super) fn with_input_issuer(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        emit: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if let Some(claim) = &self.input_claim
            && claim.program != block.as_ref()
        {
            return Err(Error::Invalid { message: "the copy issuer must run directly in every program".into() });
        }

        self.with_participants(block, Participants::CopyIssuer, |this, body| {
            if let Some(claim) = &mut this.input_claim {
                claim.issuer = Some(body.as_ref());
            }

            let result = emit(this, body);

            if let Some(claim) = &mut this.input_claim {
                claim.issuer = None;
            }

            result
        })
    }

    /// Called at the input loop exit, before the ring drains. Other schedules emit no request here.
    pub(super) fn claim_next_program(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let Some(claim) = &mut self.input_claim else { return Ok(()) };
        if claim.issuer != Some(block.as_ref()) {
            return Err(Error::Invalid {
                message: "a work claim must run unconditionally in the copy issuer's branch".into(),
            });
        }

        let Some((response, barrier)) = claim.pending else {
            return Err(Error::Invalid { message: "the copy issuer claimed the next program twice".into() });
        };

        // Both input issuers use product_iterations, even for an empty dynamic range. Require the actual loop exit here
        // so a request cannot move into the prologue or past the drain.
        let mut prior = None;
        for operation in block.operations()? {
            prior = Some(operation?);
        }

        if prior.is_none_or(|op| op.name().as_str() != Ok("scf.for")) {
            return Err(Error::Invalid {
                message: "the copy issuer must claim work immediately after its input loop".into(),
            });
        }

        claim.pending = None;

        if let Some(progress) = self.progress {
            let bit = self.integer(block, 1, 1)?;
            let prior = append(block, arith::xori(progress.first, bit, self.location)?)?;
            self.when(block, prior, |body| {
                let one = self.integer(body, 32, 1)?;
                let previous = append(body, arith::xori(progress.phase, one, self.location)?)?;
                self.await_transfer(body, progress.read, previous)
            })?;
        }

        self.claim_grid(block, response, barrier)
    }
}

/// Phase state at the start of one program. A warp can leave the previous program as soon as its own operations are
/// done. This state is lane local and never read from another warp.
#[derive(Copy, Clone)]
pub(super) struct Progress<'c, 't> {
    /// Whether input slots and their release phases survive a successful claim.
    continuous: bool,

    /// Tensor memory allocation shared by successive programs.
    tensor: KernelValue<'c, 't>,

    /// Predicate that suppresses waits on the first program.
    first: KernelValue<'c, 't>,

    /// Barrier parity that flips for every program, including empty programs.
    phase: KernelValue<'c, 't>,

    /// Barrier parity that flips only after a non-empty loop.
    active: KernelValue<'c, 't>,

    /// Completed loop visits modulo twice the number of input slots.
    visits: KernelValue<'c, 't>,

    /// Per-group barriers that release shared output panels to the next program.
    stored: [KernelValue<'c, 't>; 2],

    /// Barrier that protects the response until every participant has read it.
    read: KernelValue<'c, 't>,

    /// Loop bound recorded during emission, used to advance the input ring.
    count: Option<KernelValue<'c, 't>>,
}

impl<'c, 't> Progress<'c, 't> {
    /// Returns whether input slots survive a successful claim.
    pub(super) fn continuous(&self) -> bool {
        self.continuous
    }

    /// Returns the persistent tensor memory allocation.
    pub(super) fn tensor(&self) -> KernelValue<'c, 't> {
        self.tensor
    }

    /// Returns the predicate for the initial program.
    pub(super) fn first(&self) -> KernelValue<'c, 't> {
        self.first
    }

    /// Returns the phase for work performed by every program.
    pub(super) fn phase(&self) -> KernelValue<'c, 't> {
        self.phase
    }

    /// Returns the phase for work performed only by non-empty programs.
    pub(super) fn active(&self) -> KernelValue<'c, 't> {
        self.active
    }

    /// Returns the visit offset carried across claims.
    pub(super) fn visits(&self) -> KernelValue<'c, 't> {
        self.visits
    }

    /// Returns the output release barriers in row group order.
    pub(super) fn stored(&self) -> &[KernelValue<'c, 't>; 2] {
        &self.stored
    }

    /// Records the loop bound once. Two loops would advance the same input ring inconsistently.
    pub(super) fn record_count(&mut self, count: KernelValue<'c, 't>) -> Result<(), Error> {
        if self.count.replace(count).is_some() {
            return Err(Error::Invalid { message: "independent progress requires a single loop".into() });
        }
        Ok(())
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Keep the tensor allocation and barrier generations across programs. Every lane queries the same response and
    /// acknowledges it after its last read. The input issuer alone waits for all acknowledgments before replacing the
    /// response. It can issue the next program's loads first. A failed claim terminates every lane and the final join
    /// precedes all invalidations.
    pub(super) fn independent_grid(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        initial: KernelValue<'c, 't>,
        storage: KernelValue<'c, 't>,
        continuous: bool,
        run: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let launch = plan.launch();
        let pipeline = plan.entry.pipeline().unwrap();
        let pointer = self.shared_address(block, storage)?;
        let address = append(block, arith::trunci(pointer, word, location)?)?;
        let response = self.shared_pointer_at(block, address)?;
        let base = self.add_offset(block, address, 16)?;
        let barrier = self.shared_pointer_at(block, base)?;
        let read = self.add_offset(block, base, 8)?;
        let read = self.shared_pointer_at(block, read)?;
        let stored = self.add_offset(block, base, 16)?;
        let stored = self.shared_pointer_at(block, stored)?;
        let panels = pipeline.output_panel_releases();
        let mut stored = [stored; 2];
        if panels == Some(2) {
            let second = self.add_offset(block, base, 24)?;
            stored[1] = self.shared_pointer_at(block, second)?;
        }
        let counts = [1, launch.threads_per_block() as usize, 1, 1];
        let counts = &counts[..2 + panels.unwrap_or(1)];
        let tensor = self.persistent_products(block, pipeline, None, None)?;

        self.with_participants(block, Participants::FirstThread, |this, body| {
            this.set_product_barriers(body, base, counts.iter().copied().enumerate(), true)
        })?;

        self.fence_async_shared(block)?;
        self.block_barrier(block)?;

        let zero = self.integer(block, 32, 0)?;
        let first = self.integer(block, 1, 1)?;
        let later = self.integer(block, 1, 0)?;
        let period = self.integer(block, 32, (2 * pipeline.stages()) as u64)?;
        let inputs = [initial, first, zero, zero, zero];
        let types = [
            self.mlir_context.index_type().as_ref(),
            self.mlir_context.signless_integer_type(1).as_ref(),
            word.as_ref(),
            word.as_ref(),
            word.as_ref(),
        ];
        let arguments = types.map(|ty| (ty, location));
        let mut program = self.mlir_context.block(&arguments);
        let current = program.argument(0)?.as_ref();
        let first = program.argument(1)?.as_ref();
        let phase = program.argument(2)?.as_ref();
        let active = program.argument(3)?.as_ref();
        let visits = program.argument(4)?.as_ref();
        self.progress = Some(Progress { continuous, tensor, first, phase, active, visits, stored, read, count: None });
        let emitted = self.with_input_claim(&mut program, response, barrier, |this, body| run(this, body, current));
        let progress = self.progress.take().unwrap();
        emitted?;
        let count = progress.count.ok_or_else(|| Error::Invalid {
            message: "missing the paired loop bound for independent progress".into(),
        })?;

        self.await_transfer(&mut program, barrier, phase)?;
        let (success, next) = self.query_grid(&mut program, launch, address)?;
        self.fence_async_shared(&mut program)?;
        self.integer_intrinsic(&mut program, "llvm.nvvm.mbarrier.arrive.shared", &[read], 64)?;

        let [phase, active, visits] = self.advance_program(&mut program, [phase, active, visits], count, period)?;
        let outputs = [next, later, phase, active, visits];
        program.append_operation(scf::condition(success, &outputs, location)?)?;
        let mut body = self.mlir_context.block(&arguments);
        let values = body.arguments().map(|arg| Ok(arg?.as_ref())).collect::<Result<Vec<_>, Error>>()?;
        body.append_operation(scf::r#yield(&values, location)?)?;
        let grid =
            block.append_operation(scf::r#while(&inputs, &types, program.try_into()?, body.try_into()?, location)?)?;

        // A panel release only covers the shared read. The same issuer must complete the disjoint global writes at grid
        // exit before any role retires the shared storage.
        let mut store_drain = None;
        if panels.is_some() {
            self.with_participants(block, Participants::Issuer(WarpRole::Store), |this, body| {
                this.finish_outputs(body)?;
                store_drain = Some(body.as_ref());
                Ok(())
            })?;
        }

        // The failing claim still completed its own program. Use the advanced visit count.
        let drain = if continuous { Some(grid.result(4)?.as_ref()) } else { None };
        self.persistent_products(block, pipeline, Some(tensor), drain)?;
        if panels.is_some() {
            let Some(issuer) = store_drain else {
                return Err(Error::Invalid { message: "missing the final output issuer".into() });
            };
            Self::verify_output_drain(block, &grid, issuer)?;
        }

        self.with_participants(block, Participants::FirstThread, |this, body| {
            this.set_product_barriers(body, base, counts.iter().copied().enumerate(), false)
        })
    }

    /// Advances the program and non-empty phases and wraps the carried input position after two rotations.
    fn advance_program(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        [phase, active, visits]: [KernelValue<'c, 't>; 3],
        count: KernelValue<'c, 't>,
        period: KernelValue<'c, 't>,
    ) -> Result<[KernelValue<'c, 't>; 3], Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let zero = self.integer(block, 32, 0)?;
        let one = self.integer(block, 32, 1)?;

        // Each program publishes divisors and outputs. Only a non-empty loop stages the invariant panels and commits
        // final products. The input ring and row handoffs advance per visit. Two ring rotations preserve every slot and
        // parity, including when the ring size is odd.
        let phase = append(block, arith::xori(phase, one, location)?)?;
        let non_empty = arith::cmpi(count, zero, IntegerComparisonPredicate::NotEqual, location)?;
        let non_empty = append(block, non_empty)?;
        let bit = append(block, arith::extui(non_empty, word, location)?)?;
        let active = append(block, arith::xori(active, bit, location)?)?;
        let visits = append(block, arith::addi(visits, count, location)?)?;
        let visits = append(block, arith::remui(visits, period, location)?)?;

        Ok([phase, active, visits])
    }

    /// The per-program trace covers source releases. Check the global wait in the issuer branch and its position
    /// between the end of the grid and the first block join.
    fn verify_output_drain(
        block: &DetachedBlock<'c, 't>,
        grid: &impl Operation<'c, 'c, 't>,
        issuer: BlockRef<'c, 'c, 't>,
    ) -> Result<(), Error> {
        let branch = issuer.parent_operation()?;
        let mut drained = false;
        for op in block.operations_after(grid)? {
            let op = op?;
            if Some(op) == branch {
                for wait in issuer.operations()? {
                    let wait = wait?;
                    if wait.name().as_str() == Ok("nvvm.cp.async.bulk.wait_group")
                        && !wait.has_attribute("read")
                        && wait.integer_attribute("group")?.signless_value() == 0
                    {
                        drained = true;
                    }
                }
            }
            // Separate register paths join with a counted CTA barrier.
            if op.name().as_str() == Ok("gpu.barrier")
                || op.name().as_str() == Ok("llvm.call_intrinsic")
                    && op.string_attribute("intrin")?.string().as_str() == Ok("llvm.nvvm.barrier.cta.sync.count")
            {
                if drained {
                    return Ok(());
                }
                break;
            }
        }
        Err(Error::Invalid {
            message: "the output issuer must drain global writes after the grid and before the final join".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use pretty_assertions::assert_eq;

    use ryft_kernels::{KernelCompiler, KernelCompilerConfiguration, KernelSetting};
    use ryft_mlir::Context;
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate;

    use crate::kernels::gpu::lowering::module::build;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, evaluate, integer_constant, lowering, producer, synchronization,
    };
    use crate::kernels::gpu::scheduling::roles::{AccumulatorStorage, ProductRoles};
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule, WarpLayout};
    use crate::kernels::gpu::tests::{named_operations, operations, projection_definition};
    use crate::kernels::gpu::{Compiler, Launch, Mma, Options, Target};

    use super::*;

    /// Builds the pipeline used to exercise independent claims.
    fn pipeline(work: &LoopWork) -> Schedule {
        Schedule::single_block(work, |pipeline| {
            for step in work.entry().loops() {
                pipeline.project(&step.body().product(0)?)?;
                pipeline.update(&step.body().product(1)?)?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_claim_after_inputs() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let order = pipeline(&work);
        let late = order.clone().with_dynamic_grid_after_inputs().unwrap();
        assert_eq!(late.clone().with_dynamic_grid_after_inputs().unwrap(), late);
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let fixed = options.clone().with_loop_schedule(order);
        let dynamic = options.with_loop_schedule(late);
        let schedule = KernelSchedule::new();
        let baseline = Plan::new(&kernel, &target, &fixed, &schedule).unwrap();
        let plan = Plan::new(&kernel, &target, &dynamic, &schedule).unwrap();
        let claim = plan.grid_claim.unwrap();
        let offset = plan.shared_memory.offsets[claim];
        assert_eq!(offset % 16, 0);
        assert_eq!(&plan.shared_memory.offsets[..claim], &baseline.shared_memory.offsets);
        assert_eq!(plan.shared_memory.buffers[claim], Plan::grid_claim_buffer());
        assert!(plan.shared_memory.bytes >= offset + 24);
        let report = Compiler.report(&kernel, &target, &dynamic, &schedule);
        let previous = Compiler.report(&kernel, &target, &fixed, &schedule);
        assert_ne!(
            Compiler.code_generation_key(&target, &dynamic, &report).unwrap(),
            Compiler.code_generation_key(&target, &fixed, &previous).unwrap(),
        );
        assert_eq!(
            report.settings()["dynamic_grid"],
            KernelSetting::Applied(format!(
                "copy issuer after inputs, response at byte {offset}, completion barrier at byte {}",
                offset + 16,
            ))
        );
        let short = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        assert!(matches!(Plan::new(&kernel, &target, &dynamic, &short), Err(Error::SharedMemory { .. })));
        let unsupported = target.clone().with_ptx_version(8, 5);
        assert!(matches!(
            Plan::new(&kernel, &unsupported, &dynamic, &schedule),
            Err(Error::Invalid { message }) if message.contains("a dynamic grid requires"),
        ));

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &dynamic, &schedule).unwrap();
        let [request] = named_operations(&module, "nvvm.clusterlaunchcontrol.try.cancel");
        let issuer = request.parent_operation().unwrap().unwrap();
        let guard = producer(issuer.operand_value(0).unwrap());
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(issuer.name().as_str(), Ok("scf.if"));
        assert_eq!(
            integer_constant(guard.operand_value(1).unwrap()),
            integer_constant(launch.operand_value(4).unwrap()) - 32
        );
        assert_eq!(
            guard.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::Equal as i64,
        );
        let visit = issuer.parent_operation().unwrap().unwrap();
        assert_eq!(visit.name().as_str(), Ok("scf.while"));
        let copies = request.parent_block().unwrap().unwrap();
        let mut before = copies.operations().unwrap().map(Result::unwrap).take_while(|op| *op != request);
        assert!(before.any(|op| op.name().as_str() == Ok("scf.for")));

        // All threads execute the same query after the input issuer has rejoined. The next phase changes even on the
        // final failure, but only a successful response can start another visit.
        let program = issuer.parent_block().unwrap().unwrap();
        let phase = program.argument(1).unwrap().as_ref();
        let condition = program.terminator().unwrap().unwrap();
        assert_eq!(condition.name().as_str(), Ok("scf.condition"));
        let query = producer(producer(condition.operand_value(0).unwrap()).operand_value(0).unwrap());
        assert!(
            query
                .string_attribute("asm_string")
                .unwrap()
                .string()
                .to_string()
                .contains("@success clusterlaunchcontrol")
        );
        assert_eq!(query.parent_block().unwrap(), Some(program));
        let mut after = program.operations_after(&query).unwrap().map(Result::unwrap);
        assert!(after.any(|op| op.name().as_str() == Ok("nvvm.fence.proxy")));
        assert!(after.any(|op| op.name().as_str() == Ok("gpu.barrier")));
        for parity in [0, 1] {
            assert_eq!(evaluate(condition.operand_value(2).unwrap(), vec![(phase, parity)]), 1 - parity);
        }
        let matching = operations(&module)
            .into_iter()
            .filter(|op| {
                matches!(op.name().as_str(), Ok("nvvm.mbarrier.arrive.expect_tx" | "nvvm.mbarrier.try_wait.parity"))
            })
            .filter(|op| op.operand_value(0).unwrap() == request.operand_value(1).unwrap())
            .collect::<Vec<_>>();
        let [charge, wait] = matching.as_slice() else { panic!("unmatched request and wait") };
        assert_eq!(integer_constant(charge.operand_value(1).unwrap()), 16);
        assert_eq!(wait.operand_value(1).unwrap(), phase);
        assert_serializes(&module);
    }

    #[test]
    fn test_claim_after_inputs_schedule() {
        let definition = projection_definition::<1, 32, 2>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        assert!(matches!(
            Schedule::ordinary(&work).with_dynamic_grid_after_inputs(),
            Err(Error::Invalid { message }) if message.contains("single-block schedule"),
        ));
        assert!(matches!(
            pipeline(&work).with_dynamic_grid_after_inputs(),
            Err(Error::Invalid { message }) if message.contains("exactly one entry loop"),
        ));
    }

    #[test]
    fn test_reject_independent_progress_without_staging() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let order = pipeline(&work).with_dynamic_grid_after_inputs().unwrap().with_independent_progress().unwrap();
        let options = Options::default().with_mma(Mma::Tmem).with_loop_schedule(order);
        assert!(matches!(
            Plan::new(&kernel, &Target::new(10, 0).unwrap(), &options, &KernelSchedule::new()),
            Err(Error::Invalid { message }) if message.contains("one paired loop with a staged invariant operand")
        ));
    }

    #[test]
    fn test_advance_program() {
        let context = Context::new();
        let location = context.unknown_location();
        let word = context.signless_integer_type(32);
        let args = [(word.as_ref(), location); 5];
        let mut block = context.block(&args);
        let [phase, active, visits, count, period] = from_fn(|i| block.argument(i).unwrap().as_ref());
        let this = lowering(&context, phase, active);
        let next = this.advance_program(&mut block, [phase, active, visits], count, period).unwrap();
        for slots in 2..=8 {
            let mut state = [0; 3];
            let mut non_empty = 0;
            let mut total = 0;
            for (i, n) in [0, 1, 0, 2, 0, 0, 17, 7, 4, 1, 31, 32, 0].into_iter().enumerate() {
                let values =
                    vec![(phase, state[0]), (active, state[1]), (visits, state[2]), (count, n), (period, 2 * slots)];
                state = next.map(|value| evaluate(value, values.clone()));
                total += n;
                non_empty += usize::from(n != 0);
                assert_eq!(state, [(i + 1) % 2, non_empty % 2, total % (2 * slots)]);
            }
        }
    }

    #[test]
    fn test_input_claim_issuer() {
        // Check the actual generated branch on two physical layouts with the same roles.
        for (copy, visits) in [(0, 0), (1, 1), (0, 2), (1, 17)] {
            let context = Context::new();
            let target = Target::new(10, 0).unwrap();
            let layout = WarpLayout::new(|roles| {
                roles.assign(WarpRole::Copy, copy..copy + 1)?;
                roles.assign(WarpRole::Store, 1 - copy..2 - copy)
            })
            .unwrap();
            let launch = Launch::new(layout.threads_per_block() as u32).unwrap();
            let storage = SharedMemory::new(vec![Plan::grid_claim_buffer()], 24).unwrap();
            let module =
                build(&context, &target, launch, "claim", &[], &storage, &[], [17, 1, 1], |block, _, shared, _| {
                    let mut lowering = lowering(&context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                    let roles = ProductRoles::shared(AccumulatorStorage::TensorMemory, launch.threads_per_block());
                    lowering.synchronization = vec![synchronization(roles.with_layout(&layout))];
                    lowering.warp_layout = Some(layout);
                    let initial = block.argument(0)?.as_ref();
                    lowering.dynamic_grid(block, launch, initial, shared[0], true, |this, program, _| {
                        this.with_input_issuer(program, |this, body| {
                            let count = this.integer(body, 32, visits)?;
                            this.product_iterations(body, count, &[], |_, _, _, _| Ok(Vec::new()))?;
                            this.claim_next_program(body)?;
                            assert!(matches!(
                                this.claim_next_program(body),
                                Err(Error::Invalid { message }) if message.contains("twice"),
                            ));
                            Ok(())
                        })
                    })
                })
                .unwrap();
            let [request] = named_operations(&module, "nvvm.clusterlaunchcontrol.try.cancel");
            let selector = request.parent_operation().unwrap().unwrap();
            let predicate = producer(selector.operand_value(0).unwrap());
            assert_eq!(integer_constant(predicate.operand_value(1).unwrap()), (32 * copy) as i64);
            let [condition] = named_operations(&module, "scf.condition");
            let visit = condition.parent_operation().unwrap().unwrap();
            assert_eq!(selector.parent_operation().unwrap().unwrap(), visit);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_input_claim_placement() {
        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let mut program = context.block(&[(index, location), (index, location)]);
        let thread = program.argument(0).unwrap().as_ref();
        let count = program.argument(1).unwrap().as_ref();
        let mut lowering = lowering(&context, thread, count);

        for (case, detail) in [
            ("missing", "did not claim"),
            ("early", "immediately after its input loop"),
            ("unconditional", "in the copy issuer"),
            ("nested", "in the copy issuer"),
            ("skippable", "directly in every program"),
        ] {
            let result = lowering.with_input_claim(&mut program, thread, count, |this, program| match case {
                "missing" => Ok(()),
                "early" => this.with_input_issuer(program, |this, body| this.claim_next_program(body)),
                "unconditional" => this.claim_next_program(program),
                "nested" => this.with_input_issuer(program, |this, _| {
                    this.claim_next_program(&mut context.block_with_no_arguments())
                }),
                "skippable" => this.with_input_issuer(&mut context.block_with_no_arguments(), |this, body| {
                    this.claim_next_program(body)
                }),
                _ => unreachable!(),
            });
            assert!(matches!(result, Err(Error::Invalid { message }) if message.contains(detail)));
            assert!(lowering.input_claim.is_none());
        }
    }
}
