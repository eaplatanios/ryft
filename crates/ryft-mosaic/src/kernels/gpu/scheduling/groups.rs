//! Orders products in a bounded loop without assuming a particular number of projections, updates or stores.
//!
//! Each group appends products to the logical issue order. Group boundaries do not request a hardware commit or
//! simultaneous issue. A shared producer runs once before its first consumer. Each reference access and each nested
//! region stays at its original position. Storage planning runs on the resulting program, so a change in the last use
//! of a value also changes the earliest point at which its storage can be reused.

use std::sync::Arc;

use ryft_core::{ArrayIrOperation, InstructionId, Operation, Program, Region, RegionId};
use ryft_kernels::{KernelDefinition, KernelExtension, KernelOperation, VerifiedKernel};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::scheduling::work::{WorkLoop, WorkProduct, WorkRegion, WorkStore};

/// A partition of the products and tile stores in one loop body. Construct it with
/// [`Schedule::with_groups`](super::Schedule::with_groups). List every product and store once. The compiler places
/// the intervening row computations by following their inputs.
pub struct ProductGroups<'o> {
    /// Loop body, including its path, to which every recorded product and store must belong.
    body: WorkRegion<'o>,

    /// Positions in the original body of the products and stores recorded so far, in the requested order.
    order: Vec<usize>,

    /// Whether each instruction of the body, indexed by its original position, already appears in `order`.
    seen: Vec<bool>,
}

impl ProductGroups<'_> {
    /// Records one non-empty group. Inputs of a product must be available when its turn comes. In particular,
    /// a group cannot consume the result of a later group.
    ///
    /// # Errors
    ///
    /// Rejects an empty group, a repeated product or a product from a different use of the loop body.
    pub fn issue(&mut self, products: &[&WorkProduct<'_>]) -> Result<(), Error> {
        if products.is_empty() {
            return Err(self.body.enclosing_loop().unwrap().invalid("a product group cannot be empty"));
        }

        for product in products {
            self.record(product.region(), product.instruction())?;
        }

        Ok(())
    }

    /// Records a tile store. The partition must preserve the order of all stores, including relaxed reductions.
    ///
    /// # Errors
    ///
    /// Rejects a repeated store or a store from a different use of the loop body.
    pub fn store(&mut self, store: &WorkStore<'_>) -> Result<(), Error> {
        self.record(store.region(), store.instruction())
    }

    /// Checks the path before indexing by position. Two loops can share the same region.
    fn record(&mut self, body: &WorkRegion<'_>, instruction: InstructionId) -> Result<(), Error> {
        if body != &self.body {
            return Err(body
                .work()
                .invalid(Some(instruction), "work belongs to a different use of the loop body".into()));
        }

        if self.seen[instruction.index()] {
            return Err(body.work().invalid(Some(instruction), "the product or store was already scheduled".into()));
        }

        self.seen[instruction.index()] = true;
        self.order.push(instruction.index());

        Ok(())
    }
}

/// The original instruction at each scheduled position of a uniquely attached loop body.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GroupOrder {
    /// Instructions of the enclosing loops, starting in the entry region and ending with the scheduled loop itself.
    path: Vec<InstructionId>,

    /// Region of the scheduled loop body in the original program.
    body: RegionId,

    /// Original position of the instruction at each scheduled position. This is a permutation of all instructions in
    /// the body, including those that the caller did not list.
    indices: Arc<[usize]>,
}

impl GroupOrder {
    /// Resolves all handles while they still borrow the work index. No program or callback enters the schedule.
    pub(super) fn new(
        step: &WorkLoop<'_>,
        build: impl FnOnce(&mut ProductGroups<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        if step.bounds().is_none() {
            return Err(step.invalid("product groups require a loop with a known counter"));
        }

        let body = step.body();
        let instructions = body.body().instructions();

        let mut groups = ProductGroups { body: body.clone(), order: Vec::new(), seen: vec![false; instructions.len()] };
        build(&mut groups)?;

        let invalid =
            |index, message: &str| step.work().invalid(Some(InstructionId::new(body.id(), index)), message.into());

        let mut products = body.products().peekable();
        if products.peek().is_none() {
            return Err(step.invalid("the selected loop has no products"));
        }

        for product in products {
            let index = product.instruction().index();
            if !groups.seen[index] {
                return Err(invalid(index, "missing product in the requested groups"));
            }
        }

        for store in body.stores() {
            let index = store.instruction().index();
            if !groups.seen[index] {
                return Err(invalid(index, "missing tile store in the requested groups"));
            }
        }

        // Number the products and stores by issue position. An effect, load or nested region separates two runs of pure
        // arithmetic. No instruction can cross such a boundary.
        let mut positions = vec![usize::MAX; instructions.len()];
        for (position, &index) in groups.order.iter().enumerate() {
            positions[index] = position;
        }

        let producers = body.producers();
        let mut indices = Vec::with_capacity(instructions.len());
        let mut next = 0;
        let mut start = 0;
        while start < instructions.len() {
            let count = instructions[start..]
                .iter()
                .take_while(|instruction| {
                    instruction.regions().is_empty()
                        && matches!(
                            instruction.operation(),
                            KernelOperation::Portable(ArrayIrOperation::Array(_)) | KernelOperation::Extension(_)
                        )
                        && instruction.operation().effects().summary().is_pure()
                })
                .count();
            let end = start + count.max(1);
            let first = next;
            for (index, &selected) in groups.seen.iter().enumerate().take(end).skip(start) {
                if selected {
                    if !(start..end).contains(&groups.order[next]) {
                        return Err(invalid(index, "the requested order crosses a reference access or nested region"));
                    }
                    next += 1;
                }
            }

            // Keep an unchanged run byte-for-byte intact. Otherwise place every row expression immediately
            // before the first group that uses it. Reverse traversal propagates that deadline to all producers.
            if groups.order[first..next].is_sorted() {
                indices.extend(start..end);
            } else {
                for index in (start..end).rev() {
                    for &input in instructions[index].inputs() {
                        if let Some(source) = producers.get(input)
                            && source >= start
                            && positions[source] > positions[index]
                        {
                            if groups.seen[source] {
                                return Err(invalid(index, "a product depends on a later product in the schedule"));
                            }
                            positions[source] = positions[index];
                        }
                    }
                }

                let mut buckets = vec![Vec::new(); next - first + 1];
                for index in start..end {
                    buckets[positions[index].min(next) - first].push(index);
                }

                indices.extend(buckets.into_iter().flatten());
            }

            start = end;
        }

        Ok(Self { path: body.path().to_vec(), body: body.id(), indices: indices.into() })
    }

    /// Returns the path through the enclosing regions, ending at the scheduled loop.
    pub(super) fn path(&self) -> &[InstructionId] {
        &self.path
    }

    /// Returns the region whose products are ordered.
    pub(crate) fn body(&self) -> RegionId {
        self.body
    }

    /// Returns the submitted instruction index at each scheduled position.
    pub(crate) fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Keeps the path for admission's unique-use check after applying this permutation. The reordered body is
    /// already in issue order, so compiling it again must leave every instruction in place.
    pub(super) fn applied(&self) -> Self {
        Self { path: self.path.clone(), body: self.body, indices: (0..self.indices.len()).collect() }
    }

    /// Maps original instruction indices to the positions used for storage planning.
    pub(crate) fn positions(&self) -> Vec<usize> {
        let mut positions = vec![0; self.indices.len()];
        for (position, &index) in self.indices.iter().enumerate() {
            positions[index] = position;
        }
        positions
    }

    /// Restores the submitted program position while keeping the diagnostic and source provenance intact.
    pub(super) fn original(&self, error: Error) -> Error {
        if let Error::Instruction { location, source } = error {
            let id = location.instruction();
            if id.region() == self.body {
                return source
                    .at_instruction(InstructionId::new(self.body, self.indices[id.index()]), location.provenance());
            }
            return Error::Instruction { location, source };
        }
        error
    }

    /// Seals the new instruction sequence before computing any placement, liveness or fusion decisions. Only
    /// pure arithmetic has moved. The kernel verifier checks the original call and reference contracts again.
    pub(super) fn apply<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Result<KernelDefinition<Extension>, Error> {
        let definition = kernel.definition();
        let program = definition.body();
        let region = program.region(self.body)?;

        // The work index maps extensions to GPU operations. Check the effects of the original instructions
        // as well, including an effect that stayed in place but another instruction crossed.
        let mut furthest = 0;
        for (position, &index) in self.indices.iter().enumerate() {
            furthest = furthest.max(index);
            let instruction = &region.instructions()[position];
            if (position != index || furthest > position) && !instruction.operation().effects().summary().is_pure() {
                return Err(Error::Invalid { message: "product groups cannot move work across effects".into() }
                    .at_instruction(InstructionId::new(self.body, position), instruction.provenance()));
            }
        }

        let mut regions = program.regions().clone().into_regions();
        regions[self.body.index()] = Region::new(
            region.atoms().to_vec(),
            region.input_ids().to_vec(),
            region.output_ids().to_vec(),
            self.indices.iter().map(|&index| region.instructions()[index].clone()).collect(),
        );
        let reordered = Program::new(
            program.input_structure().clone(),
            program.output_structure().clone(),
            regions,
            program.entry(),
        )?;
        let definition = KernelDefinition::new(definition.operation().clone(), reordered)?;

        // A changed instruction count would invalidate the positions of row roles and diagnostics.
        if definition.body().region(self.body)?.instructions().len() != self.indices.len() {
            return Err(Error::Invalid { message: "simplification changed the selected loop body".into() });
        }

        Ok(definition)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType};
    use ryft_macros::kernel;

    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::tests::{projection_definition, shared_product_loops};

    use super::*;

    /// Adds one product to a different output tile in each iteration, then copies the input tiles in a second loop.
    fn reduction_work(columns: usize) -> LoopWork {
        /// Only the first loop has a product.
        #[kernel(crate = "ryft_kernels")]
        fn reduce(
            #[input(data_type = F32, rank = 2)] matrix: &Array,
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[inout(data_type = F32, rank = 2)] output: &mut Array,
        ) {
            let values = matrix.load();
            let tiles = input.tiles([16, 16]).pad(0.0);
            let outputs = output.tiles([16, 16]);
            for index in 0..2 {
                outputs.reduce_sum([index, 0u32], tiles.load([index, 0u32]).dot::<f32>(values));
            }
            for index in 0..2 {
                outputs.reduce_sum([index, 0u32], tiles.load([index, 0u32]));
            }
        }

        let matrix = ArrayType::new_static(DataType::F32, [16, 16]);
        let array = ArrayType::new_static(DataType::F32, [32, columns]);
        LoopWork::new(&reduce::definition(&matrix, &array, &array).unwrap().verify().unwrap()).unwrap()
    }

    #[test]
    fn test_product_groups_issue() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let projection = step.body().product(0).unwrap();
        let update = step.body().product(1).unwrap();
        let invalid = |products: &[&WorkProduct<'_>], expected: &str| {
            let error = Schedule::ordinary(&work).with_groups(&step, |groups| groups.issue(products)).unwrap_err();
            let Error::Instruction { source, .. } = error else { panic!() };
            assert!(matches!(*source, Error::Invalid { message } if message == expected));
        };
        invalid(&[], "a product group cannot be empty");
        invalid(&[&projection], "missing product in the requested groups");
        invalid(&[&projection, &projection], "the product or store was already scheduled");
        invalid(&[&update, &projection], "a product depends on a later product in the schedule");

        // Different uses of a body can have identical instruction positions and the same source digest.
        let definition = shared_product_loops();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let first = work.entry().loop_at(0).unwrap();
        let other = work.entry().loop_at(1).unwrap().body().product(0).unwrap();
        let error = Schedule::ordinary(&work).with_groups(&first, |groups| groups.issue(&[&other])).unwrap_err();
        let Error::Instruction { source, .. } = error else { panic!() };
        assert!(
            matches!(*source, Error::Invalid { message } if message == "work belongs to a different use of the loop body")
        );
    }

    #[test]
    fn test_product_groups_store() {
        let (work, other) = (reduction_work(16), reduction_work(32));
        let step = work.entry().loop_at(0).unwrap();
        let product = step.body().product(0).unwrap();
        let store = step.body().store(0).unwrap();
        let foreign = other.entry().loop_at(0).unwrap().body().store(0).unwrap();
        let group = |stores: &[&WorkStore<'_>]| {
            Schedule::ordinary(&work).with_groups(&step, |groups| {
                groups.issue(&[&product])?;
                stores.iter().try_for_each(|store| groups.store(store))
            })
        };
        group(&[&store]).unwrap();
        for (stores, expected) in [
            (&[][..], "missing tile store in the requested groups"),
            (&[&store, &store], "the product or store was already scheduled"),
            (&[&foreign], "work belongs to a different use of the loop body"),
        ] {
            let Error::Instruction { location, source } = group(stores).unwrap_err() else { panic!() };
            assert_eq!(location.instruction(), store.instruction());
            assert!(matches!(*source, Error::Invalid { message } if message == expected));
        }
    }

    #[test]
    fn test_group_order_new_without_products() {
        let work = reduction_work(16);
        let step = work.entry().loop_at(1).unwrap();
        let store = step.body().store(0).unwrap();
        let error = Schedule::ordinary(&work).with_groups(&step, |groups| groups.store(&store)).unwrap_err();
        let Error::Instruction { location, source } = error else { panic!() };
        assert_eq!(location.instruction(), step.instruction());
        assert!(matches!(*source, Error::Invalid { message } if message == "the selected loop has no products"));
    }
}
