//! Kernels that assign instructions to warps.
//!
//! [`ExplicitKernel::trace`] records a kernel and its warp assignments together. Use [`ExplicitKernel::warps`] to
//! choose the warps of a group of instructions and [`ExplicitKernel::warp_specialized_pipeline`] to separate the copy
//! warp from the computation warps in a tile pipeline. To let the whole block compute each step of a pipeline, call
//! [`KernelContextExtension::tile_pipeline_group`] instead. [`ExplicitKernel::exchange`] pauses a kernel in the middle
//! of its body to combine its results with those of other devices.

use std::ops::Range;

use ryft_core::{ArrayIrType, ProgramError, StagingContext, Tracer, TypeError};
use ryft_kernels::{
    KernelCallOperation, KernelContextExtension, KernelDefinition, KernelOperation, KernelTracer, TileStream,
};

use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::scheduling::explicit::Schedule;
use crate::kernels::gpu::scheduling::work::LoopWork;
use crate::kernels::gpu::{Error, Launch};

/// Traces GPU operations and their warp assignments together. Each block runs the kernel at the coordinates mapped
/// by the [call](KernelCallOperation). An operation outside a [warp role](Self::warps) uses its usual participants,
/// including any dedicated copy and matrix issuers. The host interpreter evaluates the same array operations in program
/// order.
///
/// [Tile streams](TileStream) group the inputs of each step. Use [`KernelContextExtension::tile_pipeline_group`] to
/// compute with the whole block, or [`Self::warp_specialized_pipeline`] to assign the last warp to copies.
///
/// The builder exists only during [tracing](Self::trace). The resulting definition and schedule work with the ordinary
/// [compiler](crate::kernels::gpu::Compiler) and its [options](crate::kernels::gpu::Options::with_loop_schedule).
pub struct ExplicitKernel {
    /// First parameter reference, or the first grid coordinate of a kernel without parameters. It gives access to the
    /// builder of the entry region and is absent when the kernel has neither.
    input: Option<KernelTracer<GpuOperation>>,

    /// Warp roles in the order in which they finish staging. Each one pairs a non-empty range of instruction indices
    /// in the entry region with the range of warp indices within the block that execute those instructions.
    assignments: Vec<(Range<usize>, Range<u32>)>,

    /// Number of threads in each block. Every 32 consecutive threads form a warp.
    threads_per_block: u32,

    /// Whether the last warp of the block issues the explicit asynchronous copies of the whole kernel. Staging a step
    /// of a warp-specialized pipeline sets it.
    copy_warp: bool,
}

impl ExplicitKernel {
    /// Traces one kernel for an exact [`Launch`], even if every warp does the same work. The closure receives the
    /// builder, parameter references and grid coordinates. Use the same operations as in [`KernelDefinition::trace`],
    /// including explicit copies and waits. The compiler inherits the launch from the returned schedule and rejects a
    /// conflicting [launch request](crate::kernels::gpu::Options::with_launch). Pass the schedule to
    /// [`Options::with_loop_schedule`](crate::kernels::gpu::Options::with_loop_schedule), or extend it with further
    /// choices first (e.g., [`Schedule::with_dynamic_grid`] or [`Schedule::with_unverified_native_code`]).
    ///
    /// # Errors
    ///
    /// Propagates tracing, reference initialization and completion errors. Each role requires a valid warp range and
    /// at least one computation, reference access, copy or wait. Admission checks the operations and rejects fused
    /// accesses that would bypass the chosen warps. Keep each role and every instruction staged alongside it live so
    /// that simplification preserves the instruction ranges.
    pub fn trace(
        call: KernelCallOperation,
        launch: Launch,
        build: impl FnOnce(
            &mut Self,
            Vec<KernelTracer<GpuOperation>>,
            Vec<KernelTracer<GpuOperation>>,
        ) -> Result<(), ProgramError>,
    ) -> Result<(KernelDefinition<GpuOperation>, Schedule), Error> {
        let mut assignments = Vec::new();
        let mut count = 0;
        let mut exchanges = 0;
        let is_exchange = |operation: &KernelOperation<GpuOperation>| {
            matches!(operation, KernelOperation::Extension(GpuOperation::Exchange(_)))
        };
        let mut copy_warp = false;
        let definition = KernelDefinition::trace(call, |(references, coordinates)| {
            let input = references.first().or_else(|| coordinates.first()).cloned();
            let mut kernel = Self {
                input,
                assignments: Vec::new(),
                threads_per_block: launch.threads_per_block(),
                copy_warp: false,
            };
            build(&mut kernel, references, coordinates)?;
            assignments = kernel.assignments;
            if !assignments.is_empty()
                && let Some(input) = kernel.input
            {
                let builder = input.builder().borrow();
                count = builder.instructions().len();
                exchanges = builder.instructions().iter().filter(|row| is_exchange(row.operation())).count();
            }
            copy_warp = kernel.copy_warp;
            Ok(())
        })?;

        // Expanding an exchange loop can offset the removal of dead work. Check both counts before using
        // the original instruction indices. Every new exchange survives simplification because it has effects.
        if !assignments.is_empty() {
            let entry = definition.body().entry_region_ref();
            if entry.instructions().iter().filter(|row| is_exchange(row.operation())).count() != exchanges {
                return Err(Error::Invalid {
                    message: "an exchange loop changed the kernel's warp assignments".into(),
                });
            }
            if entry.instructions().len() != count {
                return Err(Error::Invalid {
                    message: "unused instructions changed the kernel's warp assignments".into(),
                });
            }
        }

        let work = LoopWork::new(&definition.verify()?)?;
        let schedule = Schedule::launch(&work, launch, assignments, copy_warp)?;
        Ok((definition, schedule))
    }

    /// Divides array computations and reference reads and writes among the selected warps. Each participating thread
    /// computes complete output elements, including any reductions. A read takes a snapshot before a subsequent write
    /// can change the reference. The entire block joins after each access, so a different warp can use its result.
    /// The first thread of the role issues a scalar atomic addition. Strict atomic tile additions and
    /// [elementwise updates](crate::kernels::gpu::AtomicOperation) divide the elements like writes. All three retain
    /// device ordering and join the entire block before the next access. Keep deferred reductions and matrix products
    /// outside the role.
    ///
    /// Copies may start in one role and finish in another. For a TMA transfer, the first thread in the copying role
    /// issues the transfer and the first thread in the waiting role waits for completion. For an ordinary copy the
    /// selected warps divide the transfers, but each thread must commit and wait for its own copy groups. In both cases
    /// the entire block joins at the wait before any thread reads the destination.
    ///
    /// A role can contain conditions and bounded loops. The entire block follows the same path using the shared
    /// predicate, including when the exit depends on the data. Loop predicates and scalar bookkeeping within a branch
    /// or loop keep their ordinary lowering. Keep reference accesses outside loop predicates. For example, `1..2` can
    /// assign both alternatives of a matrix computation to warp 1.
    ///
    /// ```text
    ///             all warps read the flag
    ///            ┌──────────┴──────────┐
    ///       true │                     │ false
    ///   warp 1 transposes         warp 1 squares
    ///   all warps join            all warps join
    ///            └──────────┬──────────┘
    ///               use the result
    /// ```
    ///
    /// # Errors
    ///
    /// Propagates errors from `build` and rejects a closure that stages no instructions in the entry region.
    pub fn warps<T>(
        &mut self,
        warps: Range<u32>,
        build: impl FnOnce() -> Result<T, ProgramError>,
    ) -> Result<T, ProgramError> {
        let start = self.instruction_count();
        let value = build()?;
        let end = self.instruction_count();
        if start >= end {
            return Err(
                TypeError::invalid("a warp role must stage at least one instruction in the entry region").into()
            );
        }
        self.assignments.push((start..end, warps));
        Ok(value)
    }

    /// Assigns a [role](Self::warps) and passes its warp indices to `build` as a `U32` array of shape
    /// `[warps.len(), 32]`. Row `i` contains `i` for every thread of warp `warps.start + i`. For example, in
    /// `warp_map(1..3, ...)`, warp 1 produces 32 zeros and warp 2 produces 32 ones.
    ///
    /// The closure runs once during tracing. Use the indices as array data, e.g., to select one scale per warp.
    /// They keep their values when consumed outside the role. Control flow and barrier participation follow
    /// [the same rules](Self::warps) as for a role without indices.
    ///
    /// # Errors
    ///
    /// Requires a non-empty range of complete warps within the block and a kernel parameter or grid coordinate.
    /// Propagates errors from staging the indices and from `build`.
    pub fn warp_map<T>(
        &mut self,
        warps: Range<u32>,
        build: impl FnOnce(KernelTracer<GpuOperation>) -> Result<T, ProgramError>,
    ) -> Result<T, ProgramError> {
        if warps.is_empty() || warps.end > self.threads_per_block / 32 {
            return Err(TypeError::invalid("a warp map requires a non-empty range of warps in the block").into());
        }

        let input = self.input.clone().ok_or_else(|| TypeError::invalid("a warp map requires an input"))?;
        let rows = warps.len();
        self.warps(warps, || build(input.context().iota::<u32>([rows, 32], 0)?))
    }

    /// Stages a [tile pipeline](KernelContextExtension::tile_pipeline_group) with one copy warp. The last warp issues
    /// explicit asynchronous copies throughout the kernel. Its first thread issues bulk transfers. The other warps run
    /// `compute` on each group of tiles after the corresponding waits. As in [`Self::warps`], `compute` can read and
    /// write references, with the whole block joining after each access. The whole block runs `consume`, which can
    /// store the results or update state for later steps.
    ///
    /// Each [stream](TileStream) selects one tile per step. A [runtime index](TileStream::indexed) can select different
    /// tiles on each invocation. A [dynamic block](TileStream::dynamic_blocks) preserves the rank of the source using
    /// a masked tile load. Only explicit asynchronous copies use the copy warp. `maximum_tiles` bounds the number of
    /// steps unrolled during tracing. At most `stages` groups of tiles occupy scratch. By default, a slot can be reused
    /// after its consumer returns. A [release delay](TileStream::with_release_delay) keeps it for additional steps. For
    /// manual waits, releases and shared slots across phases, use
    /// [tile pipeline phases](KernelContextExtension::tile_pipeline_phases) with [warp roles](Self::warps) in the step
    /// callback.
    ///
    /// ```text
    /// slot 0    copy 0 ── wait ── compute 0 ── consume 0 ── copy 2 ── ...
    /// slot 1      copy 1 ────────────────────────────────── wait ── compute 1 ── consume 1 ── ...
    /// ```
    ///
    /// [Buffering depth](ryft_kernels::KernelSchedule::with_buffering_depth) separately limits the number of pending
    /// vector transfers. To overlap two steps of two streams each, allow four groups. TMA requires a whole input per
    /// transfer and supports up to two pending transfers per block.
    ///
    /// # Errors
    ///
    /// Requires at least two complete warps per block. Propagates errors from [`Self::warps`], the tile pipeline and
    /// both callbacks. Keep deferred reductions and matrix products outside `compute`. A pending copy reserves its
    /// source against writes and its destination against all accesses.
    pub fn warp_specialized_pipeline<T, const N: usize>(
        &mut self,
        sources: [TileStream<'_, KernelTracer<GpuOperation>>; N],
        maximum_tiles: usize,
        stages: usize,
        mut compute: impl FnMut(usize, [KernelTracer<GpuOperation>; N]) -> Result<T, ProgramError>,
        mut consume: impl FnMut(usize, T) -> Result<(), ProgramError>,
    ) -> Result<(), ProgramError> {
        if self.threads_per_block < 64 || !self.threads_per_block.is_multiple_of(32) {
            return Err(TypeError::invalid("a warp-specialized pipeline requires at least two complete warps").into());
        }

        let input = self.input.clone().ok_or_else(|| TypeError::invalid("a tile pipeline requires inputs"))?;
        let warps = self.threads_per_block / 32 - 1;

        input.context().tile_pipeline_group(sources, maximum_tiles, stages, |index, tiles| {
            self.copy_warp = true;
            let result = self.warps(0..warps, || compute(index, tiles))?;
            consume(index, result)
        })
    }

    /// Pauses the block until this rank's [peer protocol](ryft_kernels::PeerProtocol) reaches its next
    /// [run](ryft_kernels::PeerStep::Run). The group can then read the current contents of the `publish` references,
    /// and it must store every element of the `receive` references before the body continues. Use this to combine or
    /// exchange values that the same launch has just computed. The protocol describes the signals, waits and transfers
    /// between the devices, so the body only names the arrays.
    ///
    /// A counted loop in the entry region can repeat an exchange when its trip count is known during tracing. Each
    /// iteration needs a corresponding run in the protocol. Keep warp assignments out of kernels with such loops
    /// because expanding the body changes the instruction ranges.
    ///
    /// ```text
    ///   body     write `partial` ─► exchange ┐                                       ┌► read `total`
    ///                                        │                                       │
    ///   steps    Run ────────────────────────┴► signal ─► wait ─► add the partials ──┴► Run
    /// ```
    ///
    /// To pipeline a ring, alternate two [peer outputs](ryft_kernels::PeerBinding::Output). Publish the first without
    /// receiving anything. Then publish the next output before waiting for the preceding one. The receiver signals when
    /// it has copied a value out of its slot. Wait for that signal before writing the slot again. After the last
    /// iteration, receive the final value without publishing another.
    ///
    /// A single exchange can hand a [peer output](ryft_kernels::PeerBinding::Output) to its reader without a second
    /// buffer. Write the whole tile to the next rank, then call `kernel.exchange(&[tile], &[tile])?`. After the
    /// protocol has acquired the preceding rank's stores, reads of `tile` use the local buffer. The body cannot write
    /// the tile again and the protocol cannot transfer it.
    ///
    /// Every reference must name a whole write-only parameter. The launch must have a single block. After expanding
    /// counted loops it must reach every point outside conditions and loops with no copy pending. A body with `P`
    /// points requires `P + 1` runs in the program of each rank. Only a [`PeerKernel`](ryft_kernels::PeerKernel) can
    /// execute such a body. On the GPU a wait traps after about four million polls, so a rank must publish within that
    /// time of the others.
    ///
    /// ```rust
    /// # use ryft_core::{
    /// #     Add, Array, ArrayType, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, ReferenceRead,
    /// #     ReferenceWrite,
    /// # };
    /// # use ryft_kernels::{
    /// #     Grid, KernelCallOperation, KernelParameter, KernelParameterAccess, PeerKernel, PeerReduction, PeerSignal,
    /// #     PeerStep, PeerWindow,
    /// # };
    /// # use ryft_mosaic::kernels::gpu::{ExplicitKernel, Launch};
    ///
    /// // Each device doubles its input, receives the sum over both devices and doubles that sum.
    /// let vector = ArrayType::new_static(DataType::U32, [2]);
    /// let input = KernelParameter::whole_array(vector, KernelParameterAccess::ReadOnly).unwrap();
    /// let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
    /// let parameters = vec![input, output.clone(), output.clone(), output];
    /// let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
    /// let launch = Launch::new(32).unwrap();
    /// let (definition, _) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
    ///     let [local, partial, total, result] = references.as_slice() else { unreachable!() };
    ///     let value = local.read()?;
    ///     partial.write(&value.add(&value)?)?;
    ///     kernel.exchange(&[partial], &[total])?;
    ///     let value = total.read()?;
    ///     result.write(&value.add(&value)?)
    /// })
    /// .unwrap();
    /// let kernel = PeerKernel::new(definition, vec![]).unwrap();
    ///
    /// // Both devices wait for both partial results. Each one then reads them directly from device memory.
    /// let axis = MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap();
    /// let devices = vec![Device::new(0, 0), Device::new(1, 0)];
    /// let mesh = DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices).unwrap();
    /// let (source, destination) = (PeerWindow::new(1, 0), PeerWindow::new(2, 0));
    /// let steps = [
    ///     PeerStep::Run,
    ///     PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
    ///     PeerStep::Wait { semaphore: 0, count: 2 },
    ///     PeerStep::LoadReduce { source, destination, elements: 2, reduction: PeerReduction::Sum },
    ///     PeerStep::Run,
    /// ];
    /// let protocol = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
    ///
    /// let first = [Array::vector(vec![1u32, 2]).unwrap()];
    /// let second = [Array::vector(vec![10u32, 20]).unwrap()];
    /// let outputs = protocol.interpret([&first, &second], 1).unwrap();
    /// assert_eq!(outputs[0][2], Array::vector(vec![44u32, 88]).unwrap());
    /// assert_eq!(outputs[1][2], outputs[0][2]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if both slices are empty or a reference belongs to a different trace. [`Self::trace`]
    /// checks where the body pauses and which references it names. The protocol is checked separately by
    /// [`PeerKernel::verify_protocol`](ryft_kernels::PeerKernel::verify_protocol).
    pub fn exchange<C>(&self, publish: &[&Tracer<C>], receive: &[&Tracer<C>]) -> Result<(), ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
    {
        let operation = GpuOperation::exchange(publish.len(), receive.len())?;
        let references = publish.iter().chain(receive).map(|&reference| reference.clone()).collect::<Vec<_>>();
        references[0].context().bind(KernelOperation::Extension(operation), vec![], &references).map(drop)
    }

    /// A parameter or coordinate identifies the entry region's builder throughout the trace.
    fn instruction_count(&self) -> usize {
        self.input.as_ref().map_or(0, |input| input.builder().borrow().instructions().len())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array, ArrayType, Compare, Condition, Context, DataType, Mul, Reduce, ReferenceRead, ReferenceView,
        ReferenceWrite, Sub, Transpose, Typed, bf16,
    };
    use ryft_kernels::{
        Grid, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelError,
        KernelInitializationError, KernelOperation, KernelParameter, KernelParameterAccess, KernelReferenceTarget,
        KernelSchedule, KernelSetting,
    };

    #[cfg(feature = "xla")]
    use ryft_kernels::{GridAxis, ParameterWindow};
    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::scheduling::LoopSchedule;
    use crate::kernels::gpu::tmem::TmemOperation;
    use crate::kernels::gpu::{AtomicOperation, Compiler, MatrixRef, Options, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    #[test]
    fn test_explicit_kernel_trace() {
        // All four warps compute C + A B. Only the middle two warps multiply the result by the original C.
        let accumulator = Array::matrix(32, 16, [1.0f32, 2.0, -1.0, 0.5].repeat(128)).unwrap();
        let left = Array::matrix(32, 16, vec![bf16::from_f32(1.0); 32 * 16]).unwrap();
        let right = Array::matrix(16, 16, vec![bf16::from_f32(0.5); 16 * 16]).unwrap();
        let parameters = vec![
            KernelParameter::whole_array(accumulator.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap(),
            KernelParameter::whole_array(left.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(right.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(128).unwrap();
        let trace = |wait| {
            ExplicitKernel::trace(call.clone(), launch, |kernel, references, _| {
                let context = references[0].context();
                let tile = context.scratch::<bf16>([32, 16], 16)?;
                let token = context.async_copy(&references[1], &tile)?;
                let accumulator = references[0].read()?;
                let right = references[2].read()?;
                if wait {
                    context.wait(&token)?;
                }

                let inputs = [accumulator, tile.read()?, right];
                let product = context.bind(KernelOperation::Extension(GpuOperation::WarpMma), vec![], &inputs)?;
                let adjusted = kernel.warps(1..3, || product[0].mul(&inputs[0]))?;
                let zero = context.scalar::<i64>(0)?;
                context.tile_store(&references[0], [32, 16], &[zero.clone(), zero], &adjusted)
            })
        };
        assert!(matches!(
            trace(false),
            Err(Error::Initialization(KernelInitializationError::PendingCopyAccess { .. })),
        ));

        let (definition, choice) = trace(true).unwrap();
        let expected = Array::matrix(32, 16, [9.0f32, 20.0, -7.0, 4.25].repeat(128)).unwrap();
        assert_eq!(definition.interpret(vec![accumulator, left, right], 1), Ok(vec![expected]));

        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let entry = work.entry();
        let rows = entry.rows_feeding(entry.store(0).unwrap().input()).unwrap();
        let [row] = rows.as_slice() else { panic!() };
        let plan = Schedule::ordinary(&work).with_rows(128, |roles| roles.assign(1..3, row)).unwrap();

        assert_eq!(choice, plan);
        let schedule = KernelSchedule::new();
        let options = Options::default().with_launch(launch);
        let automatic = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let explicit = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(explicit.launch(), launch);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let id = row.instruction();
        let setting = format!("row_warps[{},{}]", id.region().index(), id.index());
        assert_eq!(report.settings()[&setting], KernelSetting::Applied("1..3, strip width 1, shared memory".into()));
        assert_ne!(Compiler.code_generation_key(&target, &options, &report).unwrap(), key);
        assert_ne!(explicit.module(), automatic.module());

        let options = options.with_launch(Launch::new(64).unwrap());
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "the schedule requires one block of 128 threads",
        ));
    }

    #[test]
    fn test_explicit_kernel_trace_dead_instruction() {
        // Removing the unused multiplication would assign the role to the last multiplication instead.
        let parameter =
            KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [32]), KernelParameterAccess::ReadWrite)
                .unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let launch = Launch::new(32).unwrap();
        let result = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let input = references[0].read()?;
            let _ = input.mul(&input)?;
            let square = kernel.warps(0..1, || input.mul(&input))?;
            references[0].write(&square.mul(&input)?)
        });
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "unused instructions changed the kernel's warp assignments",
        ));
    }

    #[test]
    fn test_explicit_kernel_trace_cluster() {
        // All warps execute the same instructions. The trace still fixes both launch dimensions.
        let array = ArrayType::new_static(DataType::F32, [128]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(10, 0).unwrap();
        let block = Launch::new(64).unwrap();
        let cluster = block.with_blocks_per_cluster(2).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, cluster, |_, references, _| {
            let input = references[0].read()?;
            references[0].write(&input.mul(&input)?)
        })
        .unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let compiled = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(compiled.launch(), cluster);

        let pinned = options.clone().with_launch(cluster);
        assert_eq!(Compiler.compile(&kernel, &target, &pinned, &schedule).unwrap().hash(), compiled.hash());

        let key = |options: &Options| {
            let report = Compiler.report(&kernel, &target, options, &schedule);
            Compiler.code_generation_key(&target, options, &report).unwrap()
        };
        let traced = key(&options);
        assert_eq!(traced, key(&pinned));
        assert_ne!(traced, key(&Options::default()));

        assert!(matches!(
            Compiler.admit(&kernel, &target, &options.with_launch(block), &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "the schedule requires two blocks of 64 threads",
        ));
    }

    #[test]
    fn test_explicit_kernel_trace_control_flow() {
        // Only the second warp computes the reduction. The whole block uses its result to choose the same branch.
        let values = (0..64).map(|index| (index % 3) as f32).collect::<Vec<_>>();
        let input = Array::matrix(8, 8, values.clone()).unwrap();
        let parameters = vec![
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap(),
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [32]), KernelParameterAccess::ReadOnly)
                .unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(64).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let context = references[0].context();
            let input = references[0].read()?;
            let steps = references[1].read()?;
            let flags = references[2].read()?;
            let outputs = kernel.warps(1..2, || {
                let transpose = flags.max(&[0])?.greater_than(&context.scalar::<u32>(0)?)?;
                context.while_loop(
                    3,
                    None,
                    vec![input, steps, transpose],
                    |context, inputs| inputs[1].greater_than(&context.scalar::<i32>(0)?),
                    |context, inputs| {
                        let value = inputs[2].condition(
                            |value| value.matrix_transpose(),
                            |value| value.mul(&value),
                            inputs[0].clone(),
                        )?;
                        Ok(vec![value, inputs[1].sub(&context.scalar::<i32>(1)?)?, inputs[2].clone()])
                    },
                )
            })?;
            references[0].write(&outputs[0])
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new();
        let transpose = (0..64).map(|index| values[index % 8 * 8 + index / 8]).collect();
        let fourth = values.iter().map(|x| x * x * x * x).collect();
        for (steps, swap, expected) in [(0, false, values), (2, false, fourth), (4, true, transpose)] {
            let mut flags = vec![0u32; 32];
            flags[31] = u32::from(swap);
            let inputs = vec![input.clone(), Array::scalar(steps).unwrap(), Array::vector(flags).unwrap()];
            let outputs = Compiler.interpret(&kernel, &target, &options, &schedule, inputs, 1).unwrap();
            assert_eq!(outputs, vec![Array::matrix(8, 8, expected).unwrap()]);
        }

        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let rows = report.settings().iter().filter(|(key, _)| key.starts_with("row_warps[")).collect::<Vec<_>>();
        assert_eq!(rows.len(), 4);
        for (_, setting) in rows {
            assert_eq!(*setting, KernelSetting::Applied("1..2, strip width 1, shared memory".into()));
        }
    }

    #[test]
    fn test_explicit_kernel_trace_tensor_memory() {
        // One warp publishes the square for a block-wide tensor memory store. Two other warps use the reloaded rows.
        let values = (0..4096).map(|i| (i % 127) as f32 - 63.0).collect::<Vec<_>>();
        let input = Array::matrix(128, 32, values.clone()).unwrap();
        let parameter =
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let context = references[0].context();
            let input = references[0].read()?;
            let square = kernel.warps(0..1, || input.mul(&input))?;

            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let allocation =
                context.bind(KernelOperation::Extension(GpuOperation::Tmem(allocate.into())), vec![], &[])?;
            let matrix = MatrixRef::tmem(&allocation[0])?;
            matrix.store(&square)?;
            let rows = matrix.load()?;
            context.bind(
                KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Release.into())),
                vec![],
                &allocation,
            )?;

            let output = kernel.warps(2..4, || rows.add(&input))?;
            references[0].write(&output)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new();
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let outputs = Compiler.interpret(&kernel, &target, &options, &schedule, vec![input], 1).unwrap();
        let expected = Array::matrix(128, 32, values.into_iter().map(|x| x * x + x).collect()).unwrap();
        assert_eq!(outputs, vec![expected]);
    }

    #[test]
    fn test_explicit_kernel_trace_reference_access() {
        // The last three elements need a second turn of the producer warp. The other warp must see them too.
        let input = Array::vector((0..35).map(|index| index as f32).collect::<Vec<_>>()).unwrap();
        let parameter =
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(64).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let tile = references[0].context().scratch::<f32>([35], 16)?;
            kernel.warps(1..2, || tile.write(&references[0].read()?))?;
            kernel.warps(0..1, || {
                let value = tile.read()?;
                tile.write(&value.mul(&value)?)?;
                references[0].write(&tile.read()?.sub(&value)?)
            })
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new();
        let expected = input.mul(&input).unwrap().sub(&input).unwrap();
        let result = Compiler.interpret(&kernel, &target, &options, &schedule, vec![input], 1).unwrap();
        assert_eq!(result, vec![expected]);

        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let writes = report
            .settings()
            .values()
            .filter(|setting| matches!(setting, KernelSetting::Applied(value) if value.ends_with(", reference")));
        assert_eq!(writes.count(), 3);
    }

    #[test]
    fn test_explicit_kernel_trace_reference_windows() {
        // Each warp owns a different row. The fifth row must survive all four partial writes.
        let input = Array::matrix(5, 3, (1..=15).collect::<Vec<i32>>()).unwrap();
        let parameter =
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(12, 1).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let matrix = ReferenceView::new(references[0].clone())?;
            for warp in 0..4 {
                let row = matrix.clone().index(0, warp as usize)?;
                kernel.warps(warp..warp + 1, || {
                    let values = row.read()?;
                    row.write(&values.add(&values)?)
                })?;
            }
            Ok(())
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new();
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let result = Compiler.interpret(&kernel, &target, &options, &schedule, vec![input], 1).unwrap();
        let expected = Array::matrix(5, 3, vec![2i32, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 13, 14, 15]).unwrap();
        assert_eq!(result, vec![expected]);
    }

    #[test]
    fn test_explicit_kernel_trace_copy() {
        // The middle two warps copy more than one pair per thread. Warp 1 owns the odd tail. Warp 3 waits
        // and reads the entire tile before warp 0 writes it back.
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(128).unwrap();
        let schedule = KernelSchedule::new();
        for (count, tma) in [(131, false), (136, true)] {
            let input = Array::vector((0..count).map(|i| bf16::from_f32(i as f32 - 65.0)).collect()).unwrap();
            let parameters = vec![
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap(),
            ];
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
                let context = references[0].context();
                let tile = context.scratch::<bf16>([count], 16)?;
                let token = kernel.warps(1..3, || context.async_copy(&references[0], &tile))?;
                let values = kernel.warps(3..4, || {
                    context.wait(&token)?;
                    tile.read()
                })?;
                kernel.warps(0..1, || references[1].write(&values))
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let options = Options::default().with_tma(tma).with_loop_schedule(choice);
            let result = Compiler.interpret(&kernel, &target, &options, &schedule, vec![input.clone()], 1).unwrap();
            assert_eq!(result, vec![input]);

            Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["copy_warps[0,1]"], KernelSetting::Applied("1..3".into()));
            assert_eq!(report.settings()["wait_warps[0,2]"], KernelSetting::Applied("3..4".into()));
        }
    }

    #[test]
    fn test_explicit_kernel_warps_nested_region() {
        // An instruction staged in a loop body leaves the entry region unchanged while the body is traced.
        let array = ArrayType::new_static(DataType::F32, [32]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let result = ExplicitKernel::trace(call, Launch::new(32).unwrap(), |kernel, references, _| {
            let input = references[0].read()?;
            let output = references[0].context().for_loop(0..2, None, vec![input], |_, state| {
                Ok(vec![kernel.warps(0..1, || state[0].mul(&state[0]))?])
            })?;
            references[0].write(&output[0])
        });
        let error = TypeError::invalid("a warp role must stage at least one instruction in the entry region");
        assert!(matches!(
            result,
            Err(Error::Kernel(KernelError::Program(ProgramError::Type(reason)))) if reason == error,
        ));
    }

    #[test]
    fn test_explicit_kernel_warps_deferred_reduction() {
        let vector = ArrayType::new_static(DataType::F32, [32]);
        let total = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![total]).unwrap();
        let result = ExplicitKernel::trace(call, Launch::new(64).unwrap(), |kernel, references, _| {
            let context = references[0].context();
            let ones = context.full::<f32>([32], 1.0)?;
            let index = context.scalar::<i64>(0)?;
            kernel.warps(1..2, || context.tile_reduce_sum(&references[0], [32], &[index], &ones))
        });
        assert!(matches!(
            result.unwrap_err().into_cause(),
            Error::Invalid { message } if message == "a deferred reduction cannot finish inside a warp role",
        ));
    }

    #[test]
    fn test_explicit_kernel_warps_tile_pipeline_phases() {
        let matrix = ArrayType::new_static(DataType::F32, [4, 32]);
        let input = KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(96).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let first = references[0].slice_ranges(&[Some(0..2), None])?;
            let second = references[0].slice_ranges(&[Some(2..4), None])?;
            let phases = [[TileStream::rows(&first)], [TileStream::rows(&second)]];
            let output = ReferenceView::new(references[1].clone())?;
            references[0].context().tile_pipeline_phases(&phases, 4, 2, |phase, index, step| {
                // Warp 1 waits and takes a snapshot. Warp 2 refills that slot for the second phase.
                let values = kernel.warps(1..2, || step.wait(0))?;
                if phase == 0 {
                    kernel.warps(2..3, || step.release(0))?;
                } else {
                    step.release(0)?;
                }
                output.clone().index(0, 2 * phase + index)?.write(&values)
            })
        })
        .unwrap();

        let matrix = Array::from_fn_elements(matrix, |i| Ok(i as f32)).unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        assert_eq!(
            Compiler.interpret(&kernel, &target, &options, &schedule, vec![matrix.clone()], 1).unwrap(),
            [matrix]
        );
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let roles = |prefix: &str| {
            report
                .settings()
                .iter()
                .filter(|(key, _)| key.starts_with(prefix))
                .map(|(_, value)| value)
                .collect::<Vec<_>>()
        };
        assert_eq!(roles("wait_warps["), vec![&KernelSetting::Applied("1..2".into()); 4]);
        assert_eq!(roles("copy_warps["), vec![&KernelSetting::Applied("2..3".into()); 2]);
    }

    #[test]
    fn test_explicit_kernel_warp_map() {
        // Warps 1 and 2 compute their indices. Warp 3 sees both rows in order after the block joins.
        let matrix = ArrayType::new_static(DataType::U32, [2, 32]);
        let output = KernelParameter::whole_array(matrix, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output]).unwrap();
        let trace = |warps| {
            ExplicitKernel::trace(call.clone(), Launch::new(128).unwrap(), |kernel, references, _| {
                let context = references[0].context();
                let tile = context.scratch::<u32>([2, 32], 16)?;
                tile.write(&context.zeros::<u32>([2, 32])?)?;
                kernel.warp_map(warps, |indices| AtomicOperation::Or.update(&tile, &indices))?;
                kernel.warps(3..4, || references[0].write(&tile.read()?))
            })
        };
        let (definition, choice) = trace(1..3).unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let expected = Array::matrix(2, 32, [[0u32; 32], [1; 32]].concat()).unwrap();
        let result = Compiler.interpret(&kernel, &target, &options, &schedule, vec![], 1).unwrap();
        assert_eq!(result, vec![expected]);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let setting = KernelSetting::Applied("1..3, strip width 1, shared memory".into());
        assert_eq!(report.settings().values().filter(|value| **value == setting).count(), 1);
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();

        // The indices need an input or a grid coordinate to identify the trace.
        let empty = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let result =
            ExplicitKernel::trace(empty, Launch::new(128).unwrap(), |kernel, _, _| kernel.warp_map(1..2, |_| Ok(())));
        assert!(matches!(
            result,
            Err(Error::Kernel(KernelError::Program(ProgramError::Type(reason))))
                if reason == TypeError::invalid("a warp map requires an input"),
        ));

        let error = TypeError::invalid("a warp map requires a non-empty range of warps in the block");
        for warps in [1..1, 3..5] {
            assert!(matches!(
                trace(warps),
                Err(Error::Kernel(KernelError::Program(ProgramError::Type(reason)))) if reason == error,
            ));
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_explicit_kernel_warp_map_gpu() {
        // Warp 1 leaves the first row unchanged. Warp 2 adds one per program to the same second row.
        let input = Array::matrix(2, 32, (0..64u32).collect()).unwrap();
        let parameter = (input.r#type().into_owned(), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray);
        let grid = Grid::new(vec![GridAxis::parallel(3usize)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, vec![parameter], vec![]).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, Launch::new(128).unwrap(), |kernel, references, _| {
            let context = references[0].context();
            let zero = context.scalar::<i64>(0)?;
            kernel.warp_map(1..3, |indices| {
                context.tile_atomic_accumulate(&references[0], [2, 32], &[zero.clone(), zero], &indices)
            })
        })
        .unwrap();

        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(10, 0).unwrap(),
            Options::default().with_loop_schedule(choice),
            KernelSchedule::new(),
            MosaicGpuCustomCallAdapter,
            3,
        )
        .unwrap();
        let expected = Array::matrix(2, 32, (0..32u32).chain(35..67).collect()).unwrap();
        let actual = run_gpu_kernel(&gpu_session(), &definition, binding, &[input]);
        assert_eq!(actual, expected.logical_bytes());
    }

    #[test]
    fn test_explicit_kernel_warp_specialized_pipeline() {
        let array = ArrayType::new_static(DataType::F32, [3, 32]);
        let vector = ArrayType::new_static(DataType::F32, [96]);
        let left = KernelParameter::whole_array(vector, KernelParameterAccess::ReadOnly).unwrap();
        let right = KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(array, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![left, right, output]).unwrap();
        let trace = |launch: Launch, specialized: bool| {
            ExplicitKernel::trace(call.clone(), launch, |kernel, references, _| {
                let blocks = TileStream::blocks(&references[0], &[32], &[[2], [0], [1]]);
                let sources = [blocks, TileStream::rows(&references[1])];
                let output = ReferenceView::new(references[2].clone())?;
                let store = |index, sum| output.clone().index(0, index)?.write(&sum);
                if specialized {
                    kernel.warp_specialized_pipeline(sources, 3, 2, |_, [x, y]| x.add(&y), store)
                } else {
                    references[0].context().tile_pipeline_group(sources, 3, 2, |index, [x, y]| store(index, x.add(&y)?))
                }
            })
        };

        let target = Target::new(9, 0).unwrap();
        let error = TypeError::invalid("a warp-specialized pipeline requires at least two complete warps");
        assert!(matches!(
            trace(Launch::new(32).unwrap(), true),
            Err(Error::Kernel(KernelError::Program(ProgramError::Type(reason)))) if reason == error,
        ));

        // Step two reuses the scratch slots of step zero. Each row must still have its own sum.
        let launch = Launch::new(96).unwrap();
        let (ordinary, _) = trace(launch, false).unwrap();
        let (definition, choice) = trace(launch, true).unwrap();
        assert_eq!(definition.semantic_key().unwrap(), ordinary.semantic_key().unwrap());

        let choice = LoopSchedule::from(choice);
        let roles = choice.ordinary_choices().unwrap().rows();
        let warps = roles.values().map(|role| role.warps().clone()).collect::<Vec<_>>();
        assert_eq!(warps, [0..2, 0..2, 0..2]);

        let x = Array::vector((0..96).map(|i| i as f32).collect()).unwrap();
        let y = Array::matrix(3, 32, (0..96).map(|i| (i / 32 + 1) as f32).collect()).unwrap();
        let expected =
            Array::matrix(3, 32, (65..=96).chain(2..=33).chain(35..=66).map(|i| i as f32).collect()).unwrap();
        assert_eq!(definition.interpret(vec![x, y], 1), Ok(vec![expected]));

        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(4).unwrap());
        let options = Options::default().with_loop_schedule(choice);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.settings()["copy_warp"], KernelSetting::Applied("last warp".into()));
        assert_eq!(report.effective_schedule().producer_warps(), Some(NonZeroUsize::MIN));
        assert_eq!(report.effective_schedule().buffering_depth(), schedule.buffering_depth());
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
    }

    #[test]
    fn test_explicit_kernel_warp_specialized_pipeline_indexed() {
        let tiles = ArrayType::new_static(DataType::F32, [3, 3, 6]);
        let result = ArrayType::new_static(DataType::F32, [3, 4]);
        let input = KernelParameter::whole_array(tiles.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let index =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(result, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, index.clone(), index, output]).unwrap();
        let target = Target::new(9, 0).unwrap();
        let launch = Launch::new(64).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let row = references[1].read()?;
            let column = references[2].read()?;
            let positions = [[row.clone(), column.clone()], [column, row.clone()], [row.clone(), row]];
            let source = references[0].slice_ranges(&[Some(1..3), None, Some(1..5)])?;
            let stream = TileStream::indexed(&source, &positions).with_release_delay(1);
            let output = ReferenceView::new(references[3].clone())?;
            kernel.warp_specialized_pipeline(
                [stream],
                3,
                2,
                |_, [tile]| tile.add(&tile),
                |index, tile| output.clone().index(0, index)?.write(&tile),
            )
        })
        .unwrap();

        // Index relative to the slice. The tiles start at [2, 0, 1], [1, 2, 1] and [2, 2, 1] in the input.
        let tiles = Array::from_fn_elements(tiles, |i| Ok(i as f32)).unwrap();
        let inputs = vec![tiles, Array::scalar(-1i32).unwrap(), Array::scalar(0i32).unwrap()];
        let expected =
            Array::matrix(3, 4, vec![74.0f32, 76.0, 78.0, 80.0, 62.0, 64.0, 66.0, 68.0, 98.0, 100.0, 102.0, 104.0])
                .unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        assert_eq!(Compiler.interpret(&kernel, &target, &options, &schedule, inputs, 1).unwrap(), [expected]);
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
    }

    #[test]
    fn test_explicit_kernel_warp_specialized_pipeline_dynamic_blocks() {
        let matrix = ArrayType::new_static(DataType::F32, [3, 5]);
        let tiles = ArrayType::new_static(DataType::F32, [2, 2, 3]);
        let source = KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let index =
            KernelParameter::whole_array(ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly).unwrap();
        let addend = KernelParameter::whole_array(tiles.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(tiles.clone(), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![source, index, addend, output]).unwrap();
        let target = Target::new(9, 0).unwrap();
        let launch = Launch::new(64).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let zero = references[0].context().scalar::<u32>(0)?;
            let index = references[1].read()?;
            let positions = [[zero.clone(), index.clone()], [index, zero]];
            let input = TileStream::dynamic_blocks(&references[0], &[2, 3], &positions);
            let output = ReferenceView::new(references[3].clone())?;
            kernel.warp_specialized_pipeline(
                [input, TileStream::rows(&references[2])],
                2,
                1,
                |_, [x, y]| x.add(&y),
                |index, tile| output.clone().index(0, index)?.write(&tile),
            )
        })
        .unwrap();

        // The masked tile load supplies zeros at the right and bottom edges. The copy warp still brings in the full
        // addend for both steps.
        let matrix = Array::from_fn_elements(matrix, |i| Ok(i as f32)).unwrap();
        let addend = Array::from_fn_elements(tiles.clone(), |i| Ok(1.0f32 + (i / 6) as f32)).unwrap();
        let inputs = vec![matrix, Array::scalar(1u32).unwrap(), addend];
        let expected =
            Array::from_elements(tiles, &[4.0f32, 5.0, 1.0, 9.0, 10.0, 1.0, 12.0, 13.0, 14.0, 2.0, 2.0, 2.0]).unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new();
        assert_eq!(Compiler.interpret(&kernel, &target, &options, &schedule, inputs, 1).unwrap(), [expected]);
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
    }

    #[test]
    fn test_explicit_kernel_exchange_loop() {
        let vector = ArrayType::new_static(DataType::U32, [2]);
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output.clone(), output]).unwrap();
        let trace = |assign| {
            ExplicitKernel::trace(call.clone(), Launch::new(32).unwrap(), |kernel, references, _| {
                let context = references[0].context().clone();
                let references = context.for_loop(0..2, None, references, |_, state| {
                    kernel.exchange(&[], &[&state[0]])?;
                    Ok(state)
                })?;

                let copy = || references[1].write(&references[0].read()?);
                if assign { kernel.warps(0..1, copy) } else { copy() }
            })
        };

        // The schedule must refer to the two expanded exchanges, even if the author wrote just one.
        let (definition, _) = trace(false).unwrap();
        let kernel = ryft_kernels::PeerKernel::new(definition, vec![]).unwrap();
        assert_eq!(kernel.exchange_points(), 2);
        assert!(matches!(
            trace(true),
            Err(Error::Invalid { message }) if message == "an exchange loop changed the kernel's warp assignments",
        ));
    }

    #[test]
    fn test_explicit_kernel_exchange() {
        let vector = ArrayType::new_static(DataType::U32, [2]);
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output.clone(), output]).unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(32).unwrap();
        let result = ExplicitKernel::trace(call.clone(), launch, |kernel, _, _| {
            kernel.exchange(&[] as &[&KernelTracer<GpuOperation>], &[])
        });
        let error = TypeError::invalid("an exchange point requires at least one reference");
        assert!(matches!(
            result,
            Err(Error::Kernel(KernelError::Program(ProgramError::Type(reason)))) if reason == error,
        ));

        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            kernel.exchange(&[], &[&references[0], &references[1]])
        })
        .unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<u32[2]>, %1:ref<u32[2]> .
                let () = mosaic_gpu.exchange [publish=0, receive=2] %0 %1
                in ()"
            },
        );

        // Without a protocol nothing would fill the outputs, on the host as well as on the device.
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::new();
        let message = "kernel compiler `ryft_mosaic::kernels::gpu` cannot implement `mosaic_gpu.exchange` contract \
                       `an exchange point requires a verified peer protocol`: missing Mosaic GPU lowering at ^0[0]";
        let compiled = Compiler.compile(&kernel, &target, &options, &schedule);
        assert_eq!(compiled.unwrap_err().to_string(), message);
        let interpreted = Compiler.interpret(&kernel, &target, &options, &schedule, vec![], 1);
        assert_eq!(interpreted.unwrap_err().to_string(), message);
    }
}
